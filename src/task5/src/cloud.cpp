// 第五关点云处理：裁剪 -> 体素降采样 -> 统计滤波 -> 欧式聚类
//
// 输入 /cloud_registered（world 系，~offset_x/~offset_y 平移到 local）
// 输出 /cloud_processed（障碍簇点云）
//      /pipeline_result（Float32MultiArray，每 3 个数 x, y, r）
//
// 每个簇近似成圆柱：中心为质心，r 为到质心的最大水平距离。

#include <algorithm>
#include <cmath>
#include <clocale>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_msgs/Float32MultiArray.h>

#include <pcl/common/io.h>
#include <pcl/filters/crop_box.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl_conversions/pcl_conversions.h>

namespace {

using Cloud = pcl::PointCloud<pcl::PointXYZ>;

ros::Publisher g_pub_cloud;   // /cloud_processed
ros::Publisher g_pub_obs;     // /pipeline_result
double g_offset_x = 0.0;      // 输入系 -> local 的平移
double g_offset_y = 0.0;
std::string g_out_frame;      // 非空则改写 header.frame_id

void cloudCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
  // 点云频率可能很高，10 Hz 处理一次就够避障用
  static ros::Time last;
  static bool logged_frame = false;
  const ros::Time now = ros::Time::now();
  if (!last.isZero() && now < last) last = ros::Time();  // 仿真重置后时间回跳
  if (!last.isZero() && (now - last).toSec() < 0.1) return;
  last = now;
  if (!logged_frame) {
    logged_frame = true;
    ROS_INFO("cloud: 第一帧 frame_id=%s（必须和 odom 同系，否则设 ~offset_x/~offset_y）",
             msg->header.frame_id.c_str());
  }

  // 这一帧没有可用点时也发空障碍，避免 avoidance 一直用旧障碍
  auto publish_empty = [](const std_msgs::Header& header) {
    sensor_msgs::PointCloud2 empty_cloud;
    empty_cloud.header = header;
    if (empty_cloud.header.stamp.isZero()) empty_cloud.header.stamp = ros::Time::now();
    g_pub_cloud.publish(empty_cloud);
    g_pub_obs.publish(std_msgs::Float32MultiArray());
  };

  Cloud::Ptr raw(new Cloud);
  pcl::fromROSMsg(*msg, *raw);
  if (raw->empty()) {
    publish_empty(msg->header);
    return;
  }

  // NaN / Inf 先剔掉，否则后面的 KdTree 和聚类会出错
  Cloud::Ptr input(new Cloud);
  input->reserve(raw->size());
  for (const auto& p : raw->points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
    input->push_back(pcl::PointXYZ(static_cast<float>(p.x + g_offset_x),
                                   static_cast<float>(p.y + g_offset_y), p.z));
  }
  if (input->empty()) {
    publish_empty(msg->header);
    return;
  }

  // 1) 裁剪：切掉场地外、地面以下、2.2 m 以上（第五关场地 local x∈[-1,17]）
  Cloud::Ptr cropped(new Cloud);
  pcl::CropBox<pcl::PointXYZ> crop;
  crop.setInputCloud(input);
  crop.setMin(Eigen::Vector4f(-2.0f, -6.0f, 0.25f, 1.0f));
  crop.setMax(Eigen::Vector4f(18.0f, 6.0f, 2.2f, 1.0f));
  crop.filter(*cropped);
  if (cropped->empty()) {
    publish_empty(msg->header);
    return;
  }

  // 2) 降采样：同一根柱子扫很多遍，每 8 cm 留一个重心
  Cloud::Ptr down(new Cloud);
  pcl::VoxelGrid<pcl::PointXYZ> voxel;
  voxel.setInputCloud(cropped);
  voxel.setLeafSize(0.08f, 0.08f, 0.08f);
  voxel.filter(*down);

  // 3) 去噪：只在有明显离群点时删（meanK/stddev 都放宽，别把稀疏柱子整根删掉）
  Cloud::Ptr clean(new Cloud);
  pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
  sor.setInputCloud(down);
  sor.setMeanK(10);
  sor.setStddevMulThresh(1.5);
  sor.filter(*clean);
  if (clean->empty()) {
    publish_empty(msg->header);
    return;
  }

  // 4) 聚类：按空间连通性把柱子/门/环分成一簇一簇
  pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
  tree->setInputCloud(clean);
  pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
  ec.setClusterTolerance(0.35);
  ec.setMinClusterSize(4);   // 8 太严：2 m 外的柱子只有 6 个点，整根会被丢掉
  ec.setMaxClusterSize(5000);
  ec.setSearchMethod(tree);
  ec.setInputCloud(clean);
  std::vector<pcl::PointIndices> clusters;
  ec.extract(clusters);

  // 5) 每簇压成一个圆柱：质心 + 最大水平半径
  Cloud selected;
  std_msgs::Float32MultiArray obstacles;
  for (const auto& cluster : clusters) {
    Cloud one;
    pcl::copyPointCloud(*clean, cluster.indices, one);
    if (one.empty()) continue;

    double cx = 0.0, cy = 0.0;
    for (const auto& p : one.points) {
      cx += p.x;
      cy += p.y;
    }
    cx /= static_cast<double>(one.size());
    cy /= static_cast<double>(one.size());

    double r = 0.0;
    for (const auto& p : one.points) {
      r = std::max(r, std::hypot(p.x - cx, p.y - cy));
    }
    // 墙/门这种几米长的大簇不做 APF 斥力（航点已经避开了）；
    // 柱子(r≈0.15)、方环框(r≈0.65) 都能留下
    if (r > 0.9) continue;

    selected.points.insert(selected.points.end(), one.points.begin(), one.points.end());
    obstacles.data.push_back(static_cast<float>(cx));
    obstacles.data.push_back(static_cast<float>(cy));
    obstacles.data.push_back(static_cast<float>(r));
  }
  selected.width = static_cast<std::uint32_t>(selected.points.size());
  selected.height = 1;
  selected.is_dense = true;

  sensor_msgs::PointCloud2 out_msg;
  pcl::toROSMsg(selected, out_msg);
  out_msg.header = msg->header;
  out_msg.header.stamp = now;
  if (!g_out_frame.empty()) out_msg.header.frame_id = g_out_frame;
  if (out_msg.header.frame_id.empty()) out_msg.header.frame_id = "map";
  g_pub_cloud.publish(out_msg);
  g_pub_obs.publish(obstacles);

  ROS_INFO_THROTTLE(5.0, "cloud: 输入 %zu -> 裁剪 %zu -> 降采样 %zu -> 去噪 %zu | 障碍 %zu",
                    input->size(), cropped->size(), down->size(), clean->size(),
                    obstacles.data.size() / 3);
}

}  // namespace

int main(int argc, char** argv) {
  std::setlocale(LC_ALL, "");

  ros::init(argc, argv, "cloud");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");

  std::string cloud_topic = "/cloud_registered";
  pnh.param<std::string>("cloud_topic", cloud_topic, cloud_topic);
  pnh.param<std::string>("output_frame", g_out_frame, g_out_frame);
  pnh.param("offset_x", g_offset_x, g_offset_x);
  pnh.param("offset_y", g_offset_y, g_offset_y);

  g_pub_cloud = nh.advertise<sensor_msgs::PointCloud2>("/cloud_processed", 1);
  g_pub_obs = nh.advertise<std_msgs::Float32MultiArray>("pipeline_result", 1);
  ros::Subscriber sub = nh.subscribe(cloud_topic, 1, cloudCallback);

  ROS_INFO("cloud 启动：%s -> /cloud_processed + /pipeline_result（offset=%.2f,%.2f）",
           cloud_topic.c_str(), g_offset_x, g_offset_y);
  ros::spin();
  return 0;
}
