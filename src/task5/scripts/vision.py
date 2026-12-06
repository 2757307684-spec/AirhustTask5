#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第五关视觉：二维码 + 三张图片识别

发布
  /vision/qr_text  std_msgs/String，latched，doubao / qianwen / pangu
  /vision/pads     std_msgs/String，JSON：
                   {"stamp":..,"alt":..,"pads":[{"name":..,"dx":..,"dy":..,"conf":..}]}
                   dx/dy 为图片中心相对机体的偏移（米，机体系）

二维码先用 detectAndDecode；apt 版 OpenCV 4.2 不带 QUIRC 解不出内容时，
用 detect() 定位、透视拉正后和 templates/qr_*.png 比对，连续 3 帧一致才发布。
图片用 color_recognize.py 的颜色比例判断，颜色区域质心算偏移。
"""

import glob
import json
import os
import sys

import cv2
import numpy as np
import rospy

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from color_recognize import COLOR_RANGES, color_ratios, decide  # noqa: E402
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

NAMES = ("doubao", "qianwen", "pangu")
PAD_COLOR = {"qianwen": "purple", "pangu": "red", "doubao": "dark"}
QR_SIDE = 210
QR_MIN_SCORE = 0.60
QR_MIN_MARGIN = 0.20
QR_VOTES = 3
QR_SHIFT = 15


class VisionNode(object):
    def __init__(self):
        self.bridge = CvBridge()
        self.qr_detector = cv2.QRCodeDetector()
        self.qr_sent = False
        self.qr_votes = []
        self.alt = 0.0
        self.last_t = rospy.Time(0)
        self.last_img = rospy.Time(0)
        self.got_img = False

        # 收到 camera_info 前先用 640x480、FOV 60° 的估计值
        self.fx = self.fy = 554.0
        self.cx, self.cy = 320.0, 240.0

        self.publish_rate = float(rospy.get_param("~publish_rate", 5.0))
        self.qr_templates = self.load_qr_templates(rospy.get_param("~template_dir", ""))

        camera_topic = rospy.get_param("~camera_topic", "/usb_cam/image_raw")
        info_topic = rospy.get_param("~camera_info_topic", "/usb_cam/camera_info")
        alt_topic = rospy.get_param("~alt_topic", "/mavros/local_position/odom")

        self.qr_pub = rospy.Publisher("/vision/qr_text", String, queue_size=1, latch=True)
        self.pads_pub = rospy.Publisher("/vision/pads", String, queue_size=1)
        rospy.Subscriber(alt_topic, Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber(info_topic, CameraInfo, self.info_cb, queue_size=1)
        rospy.Subscriber(camera_topic, Image, self.image_cb, queue_size=1, buff_size=2 ** 24)
        rospy.Timer(rospy.Duration(5.0), self.watchdog)
        rospy.loginfo("vision: 相机 %s，二维码模板 %d 个", camera_topic, len(self.qr_templates))

    def load_qr_templates(self, path):
        templates = {}
        if not path:
            path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "templates")
        for name in NAMES:
            hits = glob.glob(os.path.join(path, "**", "qr_%s.png" % name), recursive=True)
            img = cv2.imread(hits[0], cv2.IMREAD_GRAYSCALE) if hits else None
            warped = self.warp_qr(img) if img is not None else None
            if warped is None:
                rospy.logwarn("vision: 读不到 qr_%s.png（%s）", name, path)
                continue
            templates[name] = warped
        return templates

    def odom_cb(self, msg):
        self.alt = msg.pose.pose.position.z

    def info_cb(self, msg):
        if msg.K[0] > 0.0:
            self.fx, self.fy = msg.K[0], msg.K[4]
            self.cx, self.cy = msg.K[2], msg.K[5]

    def watchdog(self, _event):
        if not self.got_img or (rospy.Time.now() - self.last_img).to_sec() > 5.0:
            rospy.logwarn_throttle(10.0, "vision: 5 s 没收到图像，检查 ~camera_topic")

    def image_cb(self, msg):
        now = rospy.Time.now()
        self.last_img = now
        self.got_img = True
        if (now - self.last_t).to_sec() < 1.0 / max(self.publish_rate, 1.0):
            return
        self.last_t = now
        try:
            image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as exc:  # noqa: BLE001
            rospy.logwarn_throttle(5.0, "vision: cv_bridge 失败: %s", exc)
            return

        if not self.qr_sent:
            self.try_qr(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        self.publish_pads(self.detect_pad(image))

    def try_qr(self, gray):
        for img in self.qr_variants(gray):
            try:
                text, _points, _straight = self.qr_detector.detectAndDecode(img)
            except cv2.error:
                continue
            if not text:
                continue
            text = text.strip().lower()
            for name in NAMES:
                if name in text:
                    self.publish_qr(name, "解码 %s" % text)
                    return
            rospy.logwarn_throttle(2.0, "vision: 二维码内容不认识: %s", text)

        hit = self.match_qr(gray)
        if hit is None:
            return
        name, score, second = hit
        if score < QR_MIN_SCORE or score - second < QR_MIN_MARGIN:
            self.qr_votes = []
            return
        self.qr_votes = (self.qr_votes + [name])[-QR_VOTES:]
        if len(self.qr_votes) == QR_VOTES and len(set(self.qr_votes)) == 1:
            self.publish_qr(name, "比对 %.2f / %.2f" % (score, second))

    def publish_qr(self, name, how):
        self.qr_pub.publish(String(data=name))
        self.qr_sent = True
        rospy.loginfo("vision: 二维码 = %s（%s）", name, how)

    def warp_qr(self, gray):
        """定位二维码四个角，拉正成 QR_SIDE 见方并二值化。"""
        for img, k in ((gray, 1.0), (cv2.resize(gray, None, fx=0.5, fy=0.5,
                                                interpolation=cv2.INTER_AREA), 0.5)):
            try:
                ok, pts = self.qr_detector.detect(img)
            except cv2.error:
                continue
            if not ok or pts is None:
                continue
            src = (pts.reshape(4, 2) / k).astype("float32")
            dst = np.array([[0, 0], [QR_SIDE - 1, 0], [QR_SIDE - 1, QR_SIDE - 1], [0, QR_SIDE - 1]],
                           dtype="float32")
            m = cv2.getPerspectiveTransform(src, dst)
            out = cv2.warpPerspective(gray, m, (QR_SIDE, QR_SIDE))
            _t, out = cv2.threshold(out, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return out
        return None

    def match_qr(self, gray):
        """和模板比相关性，返回 (name, 最高分, 第二名分数)。"""
        if not self.qr_templates:
            return None
        warped = self.warp_qr(gray)
        if warped is None:
            return None
        # 角点有几个像素误差、方向不定：模糊后只用模板中间部分滑动匹配，4 个方向和镜像都试
        warped = cv2.GaussianBlur(warped, (0, 0), 3)
        c = QR_SHIFT
        scores = []
        for name, tpl in self.qr_templates.items():
            core = cv2.GaussianBlur(tpl, (0, 0), 3)[c:QR_SIDE - c, c:QR_SIDE - c]
            best = -1.0
            for img in (warped, warped.T):
                for r in range(4):
                    res = cv2.matchTemplate(np.ascontiguousarray(np.rot90(img, r)), core,
                                            cv2.TM_CCOEFF_NORMED)
                    best = max(best, float(res.max()))
            scores.append((best, name))
        scores.sort(reverse=True)
        second = scores[1][0] if len(scores) > 1 else -1.0
        return scores[0][1], scores[0][0], second

    @staticmethod
    def qr_variants(gray):
        yield gray
        yield cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        yield cv2.resize(gray, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_LINEAR)

    def detect_pad(self, image):
        if self.alt < 0.3:
            return None
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        name = decide(color_ratios(hsv))
        if name not in NAMES:
            return None
        lower, upper = COLOR_RANGES[PAD_COLOR[name]]
        mask = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
        m = cv2.moments(mask, binaryImage=True)
        if m["m00"] <= 0:
            return None
        u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
        # 下视相机：图像右 = 机体 +y，图像下 = 机体 -x
        du = (u - self.cx) * self.alt / self.fx
        dv = (v - self.cy) * self.alt / self.fy
        return {"name": name, "dx": -dv, "dy": du, "conf": 1.0}

    def publish_pads(self, pad):
        msg = {"stamp": round(rospy.Time.now().to_sec(), 3), "alt": round(self.alt, 3),
               "pads": [] if pad is None else [pad]}
        self.pads_pub.publish(String(data=json.dumps(msg, separators=(",", ":"))))


def main():
    rospy.init_node("vision")
    VisionNode()
    rospy.spin()


if __name__ == "__main__":
    main()
