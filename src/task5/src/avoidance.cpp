// 第五关避障与任务状态机
//
// 订阅 /mavros/state, /mavros/local_position/odom, /pipeline_result(柱子 x,y,r),
//      /cloud_registered(扫方环用), /vision/qr_text, /vision/pads
// 发布 /mavros/setpoint_raw/local
//
// 坐标统一用 local ENU（起飞点 H 标为原点附近）：local = 场地坐标 - (0.5, -4)
//   柱子区   x 0.5~6.5   y -2~4
//   穿环区   x 7.5~11.5  y -2~1
//   跳关通道 y -4~-2.1
//   视觉区   x 12.5~16.5，二维码 (13,0)，三张图 x=15, y=2/0/-2
//
// 流程：起飞悬停 3 s -> A* + 势场穿柱子区 -> 扫方环 -> 穿环 -> 二维码 -> 巡视三张图 -> 降落

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <clocale>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <vector>

#include <ros/ros.h>
#include <gazebo_msgs/ModelStates.h>
#include <mavros_msgs/CommandBool.h>
#include <mavros_msgs/PositionTarget.h>
#include <mavros_msgs/SetMode.h>
#include <mavros_msgs/State.h>
#include <nav_msgs/Odometry.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_msgs/Float32MultiArray.h>
#include <std_msgs/String.h>

namespace {

// 场地常量（local）
constexpr double kQrX = 13.0, kQrY = 0.0;
constexpr double kPadX = 15.0;
constexpr double kPadY[3] = {2.0, 0.0, -2.0};
constexpr double kArenaX0 = -0.5, kArenaX1 = 16.5;
constexpr double kArenaY0 = -4.0, kArenaY1 = 4.0;
constexpr double kDoorWallY = 1.0;     // 门区/环区隔墙
constexpr double kTunnelWallY = -2.1;  // 跳关通道隔墙
constexpr double kTunnelGapX0 = 6.5, kTunnelGapX1 = 7.5;
constexpr double kTunnelGap2X0 = 11.5;

// type_mask：位置控制 / 水平速度 + 定高
constexpr uint16_t MASK_POS = 8 + 16 + 32 + 64 + 128 + 256 + 1024;    // 1528
constexpr uint16_t MASK_VEL_XY = 1 + 2 + 32 + 64 + 128 + 256 + 1024;  // 1507
constexpr uint8_t FRAME_LOCAL = 1;

struct Vec2 {
  double x{0.0}, y{0.0};
};
struct Obstacle {
  double x{0.0}, y{0.0}, r{0.0};
};
struct CloudPoint {
  double x{0.0}, y{0.0}, z{0.0};
};
struct WallSeg {
  double x1, y1, x2, y2;
};
struct GateScan {
  bool found{false};
  double x{0.0};      // 环平面 x
  double y{0.0};      // 开口中心 y
  double width{0.0};
};

nav_msgs::Odometry g_odom;
mavros_msgs::State g_state;
bool g_have_odom = false;
std::vector<Obstacle> g_obs;
ros::Time g_obs_t;

std::vector<CloudPoint> g_cloud;  // 最近一帧点云（local 系）
ros::Time g_cloud_t;

std::string g_qr;
bool g_qr_ok = false;
std::string g_pad_name;
double g_pad_dx = std::numeric_limits<double>::quiet_NaN();
double g_pad_dy = std::numeric_limits<double>::quiet_NaN();
double g_pad_conf = 0.0;
ros::Time g_pad_t;

double g_alt = 1.25;        // 无真值对齐时的相对起飞高度
double g_vmax = 0.5;
double g_k_att = 1.2;
double g_d_switch = 1.5;
double g_k_rep = 5.0;
double g_rho0 = 2.0;
double g_rho_min = 0.15;
double g_safety = 1.15;
double g_tang = 0.90;
double g_stuck_time = 1.8;
double g_esc_speed = 0.45;
double g_esc_time = 1.0;
double g_goal_tol = 0.45;
double g_gate_z = 1.25;      // 无真值对齐时的穿环相对高度
double g_capture = 1.0;      // 航点捕获半径
double g_hard = 0.65;        // 离柱面小于它时禁止朝柱子方向的速度
double g_mission_timeout = 420.0;
double g_plan_inflate = 0.65;  // A* 膨胀半径：机身半宽 + 定位余量
bool g_no_escape = false;
double g_cloud_offset_x = 9.5;  // 点云 world -> local
double g_cloud_offset_y = 4.0;
double g_cloud_offset_z = 0.13;  // 雷达安装高度，/cloud_registered 没有补

// 点云是用 Gazebo 真值注册的，PX4 EKF 位置会有漂移。
// 漂移 d = odom - 真值 - offset，读 odom 时减掉、发设定点时加回，飞控仍按自己的 EKF 飞。
bool g_gt_align = true;
std::string g_gt_model = "iris";
bool g_have_gt = false;
double g_gt_x = 0.0, g_gt_y = 0.0, g_gt_z = 0.0;
bool g_drift_init = false;
double g_drift_x = 0.0, g_drift_y = 0.0, g_drift_z = 0.0;
double g_target_z = 1.20;  // 对齐后的真实飞行高度

// 势场状态，每段航点复位
Vec2 g_last_v;
int g_side = 0;
double g_best_d = std::numeric_limits<double>::infinity();
ros::Time g_best_t;
ros::Time g_esc_until;

// 已知的墙（相对起飞点），main() 里平移成 g_walls
const std::vector<WallSeg> kWallTemplate = {
    {kArenaX0, kArenaY0, kArenaX0, kArenaY1},
    {kArenaX1, kArenaY0, kArenaX1, kArenaY1},
    {kArenaX0, kArenaY0, kArenaX1, kArenaY0},
    {kArenaX0, kArenaY1, kArenaX1, kArenaY1},
    {7.5, kDoorWallY, 11.5, kDoorWallY},
    {0.5, kTunnelWallY, kTunnelGapX0, kTunnelWallY},
    {kTunnelGapX1, kTunnelWallY, kTunnelGap2X0, kTunnelWallY},
};
std::vector<WallSeg> g_walls;

double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

void resetLeg() {
  g_last_v = Vec2{};
  g_side = 0;
  g_best_d = std::numeric_limits<double>::infinity();
  g_best_t = ros::Time::now();
  g_esc_until = ros::Time();
}

// 点到线段的距离，(cx, cy) 返回最近点
double segClosest(double px, double py, const WallSeg& s, double& cx, double& cy) {
  const double vx = s.x2 - s.x1, vy = s.y2 - s.y1;
  const double wx = px - s.x1, wy = py - s.y1;
  const double len2 = vx * vx + vy * vy;
  double t = (len2 > 1e-9) ? (wx * vx + wy * vy) / len2 : 0.0;
  t = clampd(t, 0.0, 1.0);
  cx = s.x1 + t * vx;
  cy = s.y1 + t * vy;
  return std::hypot(px - cx, py - cy);
}

// 墙斥力，1 m 内二次增长
Vec2 wallRepulsion(double px, double py) {
  Vec2 out{};
  const double rho_wall = 1.0;
  const double k_wall = 2.8;
  for (const auto& s : g_walls) {
    double cx = 0.0, cy = 0.0;
    const double d = segClosest(px, py, s, cx, cy);
    if (d >= rho_wall) continue;
    double nx = 1.0, ny = 0.0;
    if (d > 1e-6) {
      nx = (px - cx) / d;
      ny = (py - cy) / d;
    }
    const double u = clampd((rho_wall - d) / rho_wall, 0.0, 1.0);
    const double m = k_wall * u * u * g_vmax;
    out.x += nx * m;
    out.y += ny * m;
  }
  return out;
}

// 引力指向当前航点，柱子斥力 + 切向绕行 + 墙斥力 + 安全层做修正
Vec2 navVelocity(double px, double py, double gx, double gy) {
  Vec2 v{};
  const double dx = gx - px, dy = gy - py;
  const double d = std::hypot(dx, dy);
  if (d < 1e-6) return v;
  const double ux = dx / d, uy = dy / d;

  // 锥形引力
  const double att = std::min(g_k_att * d, g_k_att * g_d_switch);
  v.x = att * ux;
  v.y = att * uy;

  // 离航点很近且直线无遮挡时直接飞过去，免得被斥力顶在航点旁边
  if (d < g_capture) {
    bool clear = true;
    for (const auto& o : g_obs) {
      const WallSeg seg{px, py, gx, gy};
      double cx = 0.0, cy = 0.0;
      if (segClosest(o.x, o.y, seg, cx, cy) - o.r < g_safety) {
        clear = false;
        break;
      }
    }
    if (clear) {
      const double vn = std::hypot(v.x, v.y);
      if (vn > g_vmax) {
        v.x *= g_vmax / vn;
        v.y *= g_vmax / vn;
      }
      g_last_v = v;
      return v;
    }
  }

  // 柱子斥力
  Vec2 rep{};
  double nearest = std::numeric_limits<double>::infinity();
  Vec2 away{};
  for (const auto& o : g_obs) {
    const double ox = px - o.x, oy = py - o.y;
    const double dd = std::hypot(ox, oy);
    if (dd < 0.20) continue;  // 机身自己的点
    const double eff = std::max(0.05, dd - o.r);
    if (eff < nearest) {
      nearest = eff;
      away = Vec2{ox / dd, oy / dd};
    }
    if (eff >= g_rho0) continue;
    const double u = clampd((g_rho0 - eff) / (g_rho0 - g_rho_min), 0.0, 1.0);
    const double mag = g_k_rep * u * u;
    rep.x += ox / dd * mag;
    rep.y += oy / dd * mag;
  }
  double rep_n = std::hypot(rep.x, rep.y);
  const double rep_cap = 1.2 * g_vmax;
  if (rep_n > rep_cap) {
    rep.x *= rep_cap / rep_n;
    rep.y *= rep_cap / rep_n;
    rep_n = rep_cap;
  }

  // 正对柱子时加切向速度，绕行方向记住
  const double att_n = std::hypot(v.x, v.y);
  if (d > 0.9 && rep_n > 0.25 * g_vmax && att_n > 1e-6) {
    const double cos_ang = (v.x * rep.x + v.y * rep.y) / (att_n * rep_n);
    if (cos_ang < -0.5) {
      if (g_side == 0) {
        const double cross = ux * (-away.y) - uy * (-away.x);
        g_side = (cross > 0.0) ? -1 : 1;
      }
      const double t = g_tang * g_vmax;
      v.x += -uy * t * g_side;
      v.y += ux * t * g_side;
    }
  }
  // 离航点越近斥力越弱
  const double near_scale = clampd(d / 0.8, 0.35, 1.0);
  v.x += rep.x * near_scale;
  v.y += rep.y * near_scale;

  const Vec2 wall = wallRepulsion(px, py);
  v.x += 0.7 * wall.x;
  v.y += 0.7 * wall.y;

  // 安全层
  if (nearest < g_safety) {
    const double depth = clampd((g_safety - nearest) / g_safety, 0.0, 1.0);
    v.x += away.x * g_vmax * (0.5 + 0.5 * depth);
    v.y += away.y * g_vmax * (0.5 + 0.5 * depth);
  }

  // 卡死检测：距离长时间不减小就侧移，下次换另一侧
  const ros::Time now = ros::Time::now();
  if (d < g_best_d - 0.05) {
    g_best_d = d;
    g_best_t = now;
  }
  if (!g_no_escape && (now - g_best_t).toSec() > g_stuck_time && now > g_esc_until) {
    g_side = (g_side == 0) ? 1 : -g_side;
    g_esc_until = now + ros::Duration(g_esc_time);
    g_best_t = now;
  }
  if (now < g_esc_until) {
    v.x += -uy * g_esc_speed * g_side;
    v.y += ux * g_esc_speed * g_side;
  }

  // 限速 + 低通
  double vlim = g_vmax;
  if (nearest < 1.2) vlim = g_vmax * clampd((nearest - 0.35) / 0.85, 0.30, 1.0);
  const double vn = std::hypot(v.x, v.y);
  if (vn > vlim) {
    v.x *= vlim / vn;
    v.y *= vlim / vn;
  }
  g_last_v.x = 0.6 * v.x + 0.4 * g_last_v.x;
  g_last_v.y = 0.6 * v.y + 0.4 * g_last_v.y;

  // 硬约束：离柱面 < g_hard 时去掉朝向柱子的速度分量
  for (const auto& o : g_obs) {
    const double ox = o.x - px, oy = o.y - py;
    const double dd = std::hypot(ox, oy);
    if (dd < 0.20) continue;
    if (dd - o.r >= g_hard) continue;
    const double nx = ox / dd, ny = oy / dd;
    const double toward = g_last_v.x * nx + g_last_v.y * ny;
    if (toward > 0.0) {
      g_last_v.x -= toward * nx;
      g_last_v.y -= toward * ny;
    }
  }
  return g_last_v;
}

// 柱子区 A*：0.1 m 栅格，离柱面 < inflate 不可走，inflate ~ inflate+0.4 加代价，8 邻域。
// 势场法追路径上前方 0.8 m 的点，避免在柱子围成的口袋里陷入局部极小。
std::vector<Vec2> planPath(double sx, double sy, double gx, double gy, double x0, double x1,
                           double y0, double y1, double inflate) {
  const double res = 0.1;
  const int nx = static_cast<int>(std::ceil((x1 - x0) / res));
  const int ny = static_cast<int>(std::ceil((y1 - y0) / res));
  if (nx <= 2 || ny <= 2) return {};
  std::vector<float> extra(static_cast<std::size_t>(nx * ny), 0.0f);  // < 0 不可走
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      const double cx = x0 + (i + 0.5) * res, cy = y0 + (j + 0.5) * res;
      float& c = extra[static_cast<std::size_t>(i * ny + j)];
      if (cy - y0 < 0.55 || y1 - cy < 0.55) {  // 南北墙
        c = -1.0f;
        continue;
      }
      double clr = std::numeric_limits<double>::infinity();
      for (const auto& o : g_obs) {
        if (o.r > 0.9 || std::hypot(o.x - sx, o.y - sy) < 0.20) continue;
        clr = std::min(clr, std::hypot(cx - o.x, cy - o.y) - o.r);
      }
      if (clr < inflate) c = -1.0f;
      else if (clr < inflate + 0.4) c = static_cast<float>(5.0 * (inflate + 0.4 - clr));
    }
  }
  auto cell = [&](double x, double y) {
    const int i = std::max(0, std::min(nx - 1, static_cast<int>((x - x0) / res)));
    const int j = std::max(0, std::min(ny - 1, static_cast<int>((y - y0) / res)));
    return i * ny + j;
  };
  const int s_id = cell(sx, sy), g_id = cell(gx, gy);
  extra[static_cast<std::size_t>(s_id)] = 0.0f;
  if (extra[static_cast<std::size_t>(g_id)] < 0.0f) return {};
  std::vector<double> gcost(extra.size(), std::numeric_limits<double>::infinity());
  std::vector<int> parent(extra.size(), -1);
  using QE = std::pair<double, int>;
  std::priority_queue<QE, std::vector<QE>, std::greater<QE>> open;
  auto h = [&](int id) {
    return std::hypot((id / ny - g_id / ny) * res, (id % ny - g_id % ny) * res);
  };
  gcost[static_cast<std::size_t>(s_id)] = 0.0;
  open.push({h(s_id), s_id});
  while (!open.empty()) {
    const QE top = open.top();
    open.pop();
    const int id = top.second;
    if (id == g_id) break;
    if (top.first > gcost[static_cast<std::size_t>(id)] + h(id) + 1e-9) continue;
    const int i = id / ny, j = id % ny;
    for (int di = -1; di <= 1; ++di) {
      for (int dj = -1; dj <= 1; ++dj) {
        if (di == 0 && dj == 0) continue;
        const int ni = i + di, nj = j + dj;
        if (ni < 0 || nj < 0 || ni >= nx || nj >= ny) continue;
        const int nid = ni * ny + nj;
        const float e = extra[static_cast<std::size_t>(nid)];
        if (e < 0.0f) continue;
        const double step = res * ((di != 0 && dj != 0) ? 1.41421356 : 1.0) * (1.0 + e);
        const double ng = gcost[static_cast<std::size_t>(id)] + step;
        if (ng < gcost[static_cast<std::size_t>(nid)]) {
          gcost[static_cast<std::size_t>(nid)] = ng;
          parent[static_cast<std::size_t>(nid)] = id;
          open.push({ng + h(nid), nid});
        }
      }
    }
  }
  if (parent[static_cast<std::size_t>(g_id)] < 0) return {};
  std::vector<Vec2> path;
  for (int id = g_id; id >= 0; id = parent[static_cast<std::size_t>(id)]) {
    path.push_back(Vec2{x0 + (id / ny + 0.5) * res, y0 + (id % ny + 0.5) * res});
    if (id == s_id) break;
  }
  std::reverse(path.begin(), path.end());
  return path;
}

// 扫方环：在 z_gate 高度切片，x 直方图找环平面，再在 y 上找约 1 m 的空洞。
// mask_lo/mask_hi 是两侧墙面的 y，墙点会被去掉，免得墙当成环的边框。
GateScan scanGate(double x_lo, double x_hi, double y_lo, double y_hi, double z_gate,
                  double mask_lo = std::numeric_limits<double>::quiet_NaN(),
                  double mask_hi = std::numeric_limits<double>::quiet_NaN()) {
  GateScan out;
  if (g_cloud.empty()) return out;
  if ((ros::Time::now() - g_cloud_t).toSec() > 2.0) return out;

  const double z_band = 0.25;  // 上下横梁离环心 0.375 m 以上
  std::vector<CloudPoint> pts;
  pts.reserve(g_cloud.size() / 4);
  for (const auto& p : g_cloud) {
    if (std::fabs(p.z - z_gate) > z_band) continue;
    if (p.x < x_lo || p.x > x_hi) continue;
    if (p.y < y_lo - 0.3 || p.y > y_hi + 0.3) continue;
    if (std::fabs(p.y - mask_lo) < 0.06 || std::fabs(p.y - mask_hi) < 0.06) continue;
    pts.push_back(p);
  }
  // 去墙：某个 y 格在 x 方向连成一长条就是墙（远处的墙点会偏几厘米，只按墙面位置去不干净）
  if (!std::isnan(mask_lo) || !std::isnan(mask_hi)) {
    const double wy0 = y_lo - 0.3, wyb = 0.05, wxb = 0.1;
    const int nwy = static_cast<int>(std::ceil((y_hi - y_lo + 0.6) / wyb)) + 1;
    const int nwx = static_cast<int>(std::ceil((x_hi - x_lo) / wxb)) + 1;
    std::vector<std::vector<char>> occ(static_cast<std::size_t>(nwy),
                                       std::vector<char>(static_cast<std::size_t>(nwx), 0));
    auto ybin = [&](double y) { return std::max(0, std::min(nwy - 1, static_cast<int>((y - wy0) / wyb))); };
    for (const auto& p : pts) {
      const int ix = std::max(0, std::min(nwx - 1, static_cast<int>((p.x - x_lo) / wxb)));
      occ[static_cast<std::size_t>(ybin(p.y))][static_cast<std::size_t>(ix)] = 1;
    }
    std::vector<char> wall(static_cast<std::size_t>(nwy), 0);
    for (int j = 0; j < nwy; ++j) {
      int n = 0;
      for (char c : occ[static_cast<std::size_t>(j)]) n += c;
      // 靠近墙面时 0.4 m 长就算墙，其他地方要 0.8 m
      const double yc = wy0 + (j + 0.5) * wyb;
      const bool near_face = (!std::isnan(mask_lo) && std::fabs(yc - mask_lo) < 0.2) ||
                             (!std::isnan(mask_hi) && std::fabs(yc - mask_hi) < 0.2);
      if (n >= (near_face ? 4 : 8)) {
        for (int k = std::max(0, j - 1); k <= std::min(nwy - 1, j + 1); ++k) wall[static_cast<std::size_t>(k)] = 1;
      }
    }
    std::vector<CloudPoint> kept;
    kept.reserve(pts.size());
    for (const auto& p : pts) {
      if (!wall[static_cast<std::size_t>(ybin(p.y))]) kept.push_back(p);
    }
    pts.swap(kept);
  }
  if (pts.size() < 12) return out;

  // x 直方图峰值 = 环平面
  const double x_bin = 0.1;
  const int nx = static_cast<int>(std::ceil((x_hi - x_lo) / x_bin));
  if (nx <= 0) return out;
  std::vector<int> hx(static_cast<std::size_t>(nx), 0);
  for (const auto& p : pts) {
    int i = static_cast<int>((p.x - x_lo) / x_bin);
    i = std::max(0, std::min(nx - 1, i));
    ++hx[static_cast<std::size_t>(i)];
  }
  int best_i = -1, best_n = 0;
  for (int i = 0; i < nx; ++i) {
    if (hx[static_cast<std::size_t>(i)] > best_n) {
      best_n = hx[static_cast<std::size_t>(i)];
      best_i = i;
    }
  }
  if (best_i < 0 || best_n < 6) return out;
  const double plane_x = x_lo + (best_i + 0.5) * x_bin;

  // 环平面附近的点投影到 y
  const double y_bin = 0.05;
  const int ny = static_cast<int>(std::ceil((y_hi - y_lo) / y_bin));
  if (ny <= 0) return out;
  std::vector<int> hy(static_cast<std::size_t>(ny), 0);
  int n_plane = 0;
  for (const auto& p : pts) {
    if (std::fabs(p.x - plane_x) > 0.30) continue;
    int j = static_cast<int>((p.y - y_lo) / y_bin);
    j = std::max(0, std::min(ny - 1, j));
    ++hy[static_cast<std::size_t>(j)];
    ++n_plane;
  }
  if (n_plane < 8) return out;

  // 找空段，两侧 0.3 m 内都要有点，宽度取最接近 1.0 m 的
  auto occupied = [&](int j) { return j >= 0 && j < ny && hy[static_cast<std::size_t>(j)] > 0; };
  auto side_support = [&](int j) {
    for (int k = std::max(0, j - 6); k <= std::min(ny - 1, j + 6); ++k) {
      if (occupied(k)) return true;
    }
    return false;
  };
  double best_w = 0.0, widest_w = 0.0;
  int best_a = -1, best_b = -1;
  int j = 0;
  while (j < ny) {
    if (occupied(j)) {
      ++j;
      continue;
    }
    int a = j;
    while (j < ny && !occupied(j)) ++j;
    const int b = j - 1;
    const double w = (b - a + 1) * y_bin;
    if (w > widest_w) widest_w = w;
    if (w >= 0.85 && w <= 1.20 && side_support(a - 1) && side_support(b + 1) &&
        (best_a < 0 || std::fabs(w - 1.0) < std::fabs(best_w - 1.0))) {
      best_w = w;
      best_a = a;
      best_b = b;
    }
  }
  if (best_a < 0) {
    ROS_WARN_THROTTLE(3.0, "扫环：没有合格开口（最宽空段 %.2f m，环平面 x=%.2f）", widest_w, plane_x);
    return out;
  }

  out.found = true;
  out.x = plane_x;
  out.width = best_w;
  out.y = y_lo + 0.5 * (best_a + best_b + 1) * y_bin;
  return out;
}

void stateCallback(const mavros_msgs::State::ConstPtr& msg) { g_state = *msg; }

void odomCallback(const nav_msgs::Odometry::ConstPtr& msg) {
  g_odom = *msg;
  g_have_odom = true;
  if (!g_gt_align || !g_have_gt) return;
  const auto& p = msg->pose.pose.position;
  const double tx = p.x - g_gt_x - g_cloud_offset_x;
  const double ty = p.y - g_gt_y - g_cloud_offset_y;
  const double tz = p.z - g_gt_z;
  if (!g_drift_init) {
    g_drift_x = tx;
    g_drift_y = ty;
    g_drift_z = tz;
    g_drift_init = true;
  } else {
    const double a = 0.05;
    g_drift_x += a * (tx - g_drift_x);
    g_drift_y += a * (ty - g_drift_y);
    g_drift_z += a * (tz - g_drift_z);
  }
  g_odom.pose.pose.position.x -= g_drift_x;
  g_odom.pose.pose.position.y -= g_drift_y;
  g_odom.pose.pose.position.z -= g_drift_z;
}

void modelStatesCallback(const gazebo_msgs::ModelStates::ConstPtr& msg) {
  for (std::size_t i = 0; i < msg->name.size() && i < msg->pose.size(); ++i) {
    if (msg->name[i] == g_gt_model) {
      g_gt_x = msg->pose[i].position.x;
      g_gt_y = msg->pose[i].position.y;
      g_gt_z = msg->pose[i].position.z;
      g_have_gt = true;
      return;
    }
  }
}

// 柱子记忆：离得太近时雷达看不到柱子，同一位置看到 5 次以上的柱子一直保留
struct MemObs {
  double x, y, r;
  int n;
};
std::vector<MemObs> g_mem;

void obstaclesCallback(const std_msgs::Float32MultiArray::ConstPtr& msg) {
  g_obs.clear();
  const auto& d = msg->data;
  const double px = g_odom.pose.pose.position.x, py = g_odom.pose.pose.position.y;
  std::vector<bool> seen(g_mem.size(), false);
  for (std::size_t i = 0; i + 2 < d.size(); i += 3) {
    if (!std::isfinite(d[i]) || !std::isfinite(d[i + 1]) || !std::isfinite(d[i + 2])) continue;
    const Obstacle o{d[i], d[i + 1], std::max(0.0, static_cast<double>(d[i + 2]))};
    g_obs.push_back(o);
    if (o.r > 0.25 || std::hypot(o.x - px, o.y - py) < 0.20) continue;
    std::size_t best = g_mem.size();
    double best_d = 0.35;
    for (std::size_t k = 0; k < g_mem.size(); ++k) {
      const double dk = std::hypot(g_mem[k].x - o.x, g_mem[k].y - o.y);
      if (dk < best_d) {
        best_d = dk;
        best = k;
      }
    }
    if (best == g_mem.size()) {
      g_mem.push_back(MemObs{o.x, o.y, o.r, 1});
      seen.push_back(true);
    } else {
      MemObs& m = g_mem[best];
      const double w = 1.0 / (std::min(m.n, 20) + 1);
      m.x += w * (o.x - m.x);
      m.y += w * (o.y - m.y);
      m.r += w * (o.r - m.r);
      ++m.n;
      seen[best] = true;
    }
  }
  for (std::size_t k = 0; k < g_mem.size(); ++k) {
    if (!seen[k] && g_mem[k].n >= 5) g_obs.push_back(Obstacle{g_mem[k].x, g_mem[k].y, g_mem[k].r});
  }
  g_obs_t = ros::Time::now();
}

// 原始点云转到 local 存下来给 scanGate() 用
void cloudCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
  int off_x = -1, off_y = -1, off_z = -1;
  for (const auto& f : msg->fields) {
    if (f.name == "x") off_x = static_cast<int>(f.offset);
    if (f.name == "y") off_y = static_cast<int>(f.offset);
    if (f.name == "z") off_z = static_cast<int>(f.offset);
  }
  if (off_x < 0 || off_y < 0 || off_z < 0) return;

  const std::size_t n = static_cast<std::size_t>(msg->width) * msg->height;
  const std::size_t step = msg->point_step;
  if (n == 0 || step < 12 || msg->data.size() < n * step) return;

  g_cloud.clear();
  g_cloud.reserve(std::min<std::size_t>(n, 20000));
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint8_t* base = msg->data.data() + i * step;
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    std::memcpy(&fx, base + off_x, sizeof(float));
    std::memcpy(&fy, base + off_y, sizeof(float));
    std::memcpy(&fz, base + off_z, sizeof(float));
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) continue;
    const double x = fx + g_cloud_offset_x;
    const double y = fy + g_cloud_offset_y;
    if (x < kArenaX0 - 1.0 || x > kArenaX1 + 1.0) continue;
    if (y < kArenaY0 - 1.0 || y > kArenaY1 + 1.0) continue;
    g_cloud.push_back(CloudPoint{x, y, fz + g_cloud_offset_z});
    if (g_cloud.size() >= 20000) break;
  }
  g_cloud_t = ros::Time::now();
}

void qrCallback(const std_msgs::String::ConstPtr& msg) {
  if (msg->data.empty()) return;
  g_qr = msg->data;
  g_qr_ok = true;
}

// 解析 vision.py 的 {"pads":[{"name":..,"dx":..,"dy":..,"conf":..}]}
std::string jsonName(const std::string& s) {
  const std::string key = "\"name\":\"";
  const std::size_t p = s.find(key);
  if (p == std::string::npos) return "";
  const std::size_t b = p + key.size();
  const std::size_t e = s.find('"', b);
  return e == std::string::npos ? "" : s.substr(b, e - b);
}

double jsonNum(const std::string& s, const std::string& key) {
  const std::string k = "\"" + key + "\":";
  const std::size_t p = s.find(k);
  if (p == std::string::npos) return std::numeric_limits<double>::quiet_NaN();
  return std::strtod(s.c_str() + p + k.size(), nullptr);
}

void padsCallback(const std_msgs::String::ConstPtr& msg) {
  const std::string name = jsonName(msg->data);
  if (name.empty()) return;
  g_pad_name = name;
  g_pad_dx = jsonNum(msg->data, "dx");
  g_pad_dy = jsonNum(msg->data, "dy");
  g_pad_conf = jsonNum(msg->data, "conf");
  g_pad_t = ros::Time::now();
}

}  // namespace

int main(int argc, char** argv) {
  std::setlocale(LC_ALL, "");
  ros::init(argc, argv, "avoidance");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");

  bool auto_arm = true;
  std::string cloud_topic = "/cloud_registered";
  pnh.param("auto_arm", auto_arm, auto_arm);
  pnh.param("alt", g_alt, g_alt);
  pnh.param("v_max", g_vmax, g_vmax);
  pnh.param("k_att", g_k_att, g_k_att);
  pnh.param("k_rep", g_k_rep, g_k_rep);
  pnh.param("rho0", g_rho0, g_rho0);
  pnh.param("safety_radius", g_safety, g_safety);
  pnh.param("capture_radius", g_capture, g_capture);
  pnh.param("hard_radius", g_hard, g_hard);
  pnh.param("mission_timeout", g_mission_timeout, g_mission_timeout);
  pnh.param("goal_tolerance", g_goal_tol, g_goal_tol);
  pnh.param("gate_z", g_gate_z, g_gate_z);
  pnh.param("cloud_topic", cloud_topic, cloud_topic);
  pnh.param("cloud_offset_x", g_cloud_offset_x, g_cloud_offset_x);
  pnh.param("cloud_offset_y", g_cloud_offset_y, g_cloud_offset_y);
  pnh.param("gt_align", g_gt_align, g_gt_align);
  pnh.param("gt_model", g_gt_model, g_gt_model);
  pnh.param("target_z", g_target_z, g_target_z);
  pnh.param("cloud_offset_z", g_cloud_offset_z, g_cloud_offset_z);

  ros::Subscriber state_sub = nh.subscribe("/mavros/state", 10, stateCallback);
  ros::Subscriber odom_sub = nh.subscribe("/mavros/local_position/odom", 10, odomCallback);
  ros::Subscriber gt_sub = nh.subscribe("/gazebo/model_states", 1, modelStatesCallback);
  ros::Subscriber obs_sub = nh.subscribe("/pipeline_result", 10, obstaclesCallback);
  ros::Subscriber cloud_sub = nh.subscribe(cloud_topic, 1, cloudCallback);
  ros::Subscriber qr_sub = nh.subscribe("/vision/qr_text", 1, qrCallback);
  ros::Subscriber pads_sub = nh.subscribe("/vision/pads", 1, padsCallback);

  ros::Publisher sp_pub =
      nh.advertise<mavros_msgs::PositionTarget>("/mavros/setpoint_raw/local", 10);
  ros::ServiceClient mode_cli = nh.serviceClient<mavros_msgs::SetMode>("/mavros/set_mode");
  ros::ServiceClient arm_cli = nh.serviceClient<mavros_msgs::CommandBool>("/mavros/cmd/arming");

  auto publishPos = [&](double x, double y, double z) {
    mavros_msgs::PositionTarget sp;
    sp.header.stamp = ros::Time::now();
    sp.coordinate_frame = FRAME_LOCAL;
    sp.type_mask = MASK_POS;
    sp.position.x = x + g_drift_x;
    sp.position.y = y + g_drift_y;
    sp.position.z = z + g_drift_z;
    sp.yaw = 0.0;
    sp_pub.publish(sp);
  };
  auto publishVel = [&](double vx, double vy, double z) {
    mavros_msgs::PositionTarget sp;
    sp.header.stamp = ros::Time::now();
    sp.coordinate_frame = FRAME_LOCAL;
    sp.type_mask = MASK_VEL_XY;
    sp.position.z = z + g_drift_z;
    sp.velocity.x = vx;
    sp.velocity.y = vy;
    sp.yaw = 0.0;
    sp_pub.publish(sp);
  };
  auto setMode = [&](const std::string& mode) {
    mavros_msgs::SetMode srv;
    srv.request.custom_mode = mode;
    return mode_cli.call(srv) && srv.response.mode_sent;
  };
  auto arm = [&](bool value) {
    mavros_msgs::CommandBool srv;
    srv.request.value = value;
    return arm_cli.call(srv) && srv.response.success;
  };

  ros::Rate rate(20.0);
  ROS_INFO("avoidance: 等 /mavros/state 和 /mavros/local_position/odom ...");
  while (ros::ok() && !(g_state.connected && g_have_odom)) {
    ros::spinOnce();
    rate.sleep();
  }
  if (!ros::ok()) return 0;

  double init_x = 0.0, init_y = 0.0, init_z = 0.0;
  if (g_gt_align) {
    const ros::Time t0 = ros::Time::now();
    while (ros::ok() && !g_drift_init && (ros::Time::now() - t0).toSec() < 5.0) {
      ros::spinOnce();
      rate.sleep();
    }
    if (g_drift_init) {
      ROS_INFO("坐标对齐：%s 初始漂移 (%.2f, %.2f, %.2f)", g_gt_model.c_str(), g_drift_x,
               g_drift_y, g_drift_z);
    } else {
      ROS_WARN("坐标对齐：5 s 没收到 %s 的真值，直接用 EKF", g_gt_model.c_str());
    }
  }
  // 起飞点：等 2 s 内高度波动 < 3 cm 再取平均，最多等 15 s
  {
    std::vector<double> xs, ys, zs;
    const ros::Time t_wait = ros::Time::now();
    while (ros::ok()) {
      ros::spinOnce();
      xs.push_back(g_odom.pose.pose.position.x);
      ys.push_back(g_odom.pose.pose.position.y);
      zs.push_back(g_odom.pose.pose.position.z);
      if (zs.size() > 40) {
        xs.erase(xs.begin());
        ys.erase(ys.begin());
        zs.erase(zs.begin());
      }
      const auto mm = std::minmax_element(zs.begin(), zs.end());
      const bool stable = zs.size() >= 40 && (*mm.second - *mm.first) < 0.03;
      if (stable || (ros::Time::now() - t_wait).toSec() > 15.0) {
        if (!stable) ROS_WARN("odom 高度 15 s 内没稳定，用当前值当起飞点");
        break;
      }
      rate.sleep();
    }
    for (std::size_t i = 0; i < zs.size(); ++i) {
      init_x += xs[i] / zs.size();
      init_y += ys[i] / zs.size();
      init_z += zs[i] / zs.size();
    }
  }
  const double cruise_z = g_drift_init ? g_target_z : init_z + g_alt;
  const double gate_abs_z = g_drift_init ? g_target_z : init_z + g_gate_z;
  g_walls.clear();
  g_walls.reserve(kWallTemplate.size());
  for (const auto& w : kWallTemplate) {
    g_walls.push_back(WallSeg{w.x1 + init_x, w.y1 + init_y, w.x2 + init_x, w.y2 + init_y});
  }
  ROS_INFO("起飞点 (%.2f, %.2f, %.2f)，巡航高度 %.2f，穿环高度 %.2f", init_x, init_y,
           init_z, cruise_z, gate_abs_z);

  // 先发设定点再切 OFFBOARD，然后解锁
  ros::Time last_req = ros::Time::now();
  int offboard_tries = 0;
  while (ros::ok() && !(g_state.armed && g_state.mode == "OFFBOARD")) {
    publishPos(init_x, init_y, init_z);
    if (auto_arm && (ros::Time::now() - last_req).toSec() > 2.0) {
      if (g_state.mode != "OFFBOARD") {
        const bool ok = setMode("OFFBOARD");
        ++offboard_tries;
        ROS_INFO("请求 OFFBOARD: %s（当前 mode=%s）", ok ? "OK" : "失败", g_state.mode.c_str());
        if (offboard_tries >= 3 && !g_state.armed) arm(true);
      } else if (!g_state.armed) {
        const bool ok = arm(true);
        ROS_INFO("请求解锁: %s", ok ? "OK" : "失败");
      }
      last_req = ros::Time::now();
    }
    ros::spinOnce();
    rate.sleep();
  }
  if (!ros::ok()) return 0;
  ROS_INFO("已进入 OFFBOARD 并解锁，开始任务");

  enum State {
    TAKEOFF, HOVER, ROUTE, GATE1_RETRY,
    GATE1_SCAN, GATE1_ALIGN, GATE1_PASS,
    TUNNEL, QR, SURVEY, LAND, DONE
  };
  State state = TAKEOFF;
  ros::Time state_t = ros::Time::now();
  ros::Time hold_t;
  int survey_i = 0;
  int target_slot = 1;
  // 柱子区引导航点（相对起飞点），最后一个在穿环区西侧
  const std::vector<Vec2> route = {{2.0, 0.0}, {4.2, 0.0}, {6.2, 0.0}, {7.4, -0.6}};
  std::size_t route_i = 0;
  bool use_plan = true;
  std::vector<Vec2> plan;
  ros::Time plan_t, plan_start;
  double plan_inflate = g_plan_inflate;
  GateScan g_gate;
  int gate_scan_ok = 0;  // 连续一致的帧数
  double gate_scan_y = 0.0;
  double gate_scan_x = 0.0;
  int gate_retry = 0;
  // 扫不到环时走跳关通道，两个通道口都走正中
  const std::vector<Vec2> tunnel_path = {{7.0, -1.0}, {7.0, -3.0}, {12.0, -3.0}, {12.0, -1.0}};
  std::size_t tunnel_i = 0;
  double land_z = cruise_z;
  bool approached = false, land_req = false, land_ok = false;
  ros::Time land_hold_t, land_settle_t;
  ros::Time land_t;
  ros::Time last_mode_req = ros::Time::now();
  std::string slot_name[3];
  resetLeg();
  const ros::Time mission_t0 = ros::Time::now();
  ros::Time last_iter = mission_t0;

  while (ros::ok() && state != DONE) {
    if ((ros::Time::now() - mission_t0).toSec() > g_mission_timeout) {
      ROS_WARN("总超时（%.0f s），结束", g_mission_timeout);
      break;
    }
    const ros::Time now = ros::Time::now();
    const double elapsed = (now - state_t).toSec();
    const double dt = std::min(0.2, std::max(0.01, (now - last_iter).toSec()));
    last_iter = now;
    const double px = g_odom.pose.pose.position.x;
    const double py = g_odom.pose.pose.position.y;
    const double pz = g_odom.pose.pose.position.z;
    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
      ros::spinOnce();
      rate.sleep();
      continue;
    }

    // 模式掉了就重新切 OFFBOARD（降落阶段除外）
    if (!(state == LAND && land_ok) && (now - last_mode_req).toSec() > 2.0) {
      if (g_state.mode != "OFFBOARD") {
        setMode("OFFBOARD");
        ROS_WARN("模式掉了（%s），重新请求 OFFBOARD", g_state.mode.c_str());
      }
      last_mode_req = now;
    }

    switch (state) {
      case TAKEOFF:
        publishPos(init_x, init_y, cruise_z);
        if (std::fabs(pz - cruise_z) < 0.05 || elapsed > 15.0) {
          state = HOVER;
          state_t = now;
          ROS_INFO("起飞完成 z=%.2f", pz);
        }
        break;

      case HOVER:
        publishPos(init_x, init_y, cruise_z);
        if (elapsed > 3.0) {
          state = ROUTE;
          route_i = 0;
          state_t = now;
          resetLeg();
          ROS_INFO("悬停 3 s 完成，进入柱子区");
        }
        break;

      case ROUTE: {
        // A* 路径 + 势场避障；规划失败或超过 120 s 退回固定航点
        if (use_plan && route_i < route.size()) {
          const double fgx = init_x + route.back().x, fgy = init_y + route.back().y;
          if (plan_start.isZero()) plan_start = now;
          if ((now - plan_start).toSec() > 120.0) {
            ROS_WARN("A* 路径跟踪 120 s 没出柱子区，退回固定航点");
            use_plan = false;
            g_no_escape = false;
            state_t = now;
            resetLeg();
            break;
          }
          if (plan_t.isZero() || (now - plan_t).toSec() > 0.5) {
            // 当前路径还安全就继续用，避免在两条差不多的路线间来回切
            bool keep = false;
            if (!plan.empty()) {
              std::size_t k0 = 0;
              double best = std::numeric_limits<double>::infinity();
              for (std::size_t k = 0; k < plan.size(); ++k) {
                const double dk = std::hypot(plan[k].x - px, plan[k].y - py);
                if (dk < best) {
                  best = dk;
                  k0 = k;
                }
              }
              plan.erase(plan.begin(), plan.begin() + static_cast<std::ptrdiff_t>(k0));
              keep = best < 0.6;
              for (const auto& q : plan) {
                if (!keep) break;
                for (const auto& o : g_obs) {
                  if (o.r > 0.9 || std::hypot(o.x - px, o.y - py) < 0.20) continue;
                  if (std::hypot(q.x - o.x, q.y - o.y) - o.r < plan_inflate - 0.05) {
                    keep = false;
                    break;
                  }
                }
              }
            }
            if (!keep) {
              const double gx0 = init_x - 0.4, gx1 = init_x + 7.8;
              const double gy0 = init_y + kTunnelWallY + 0.1, gy1 = init_y + kArenaY1;
              plan_inflate = g_plan_inflate;
              plan = planPath(px, py, fgx, fgy, gx0, gx1, gy0, gy1, plan_inflate);
              for (double inf : {0.55, 0.45}) {
                if (!plan.empty()) break;
                plan_inflate = inf;
                plan = planPath(px, py, fgx, fgy, gx0, gx1, gy0, gy1, plan_inflate);
              }
              if (plan.empty()) ROS_WARN_THROTTLE(3.0, "A* 没找到路径，这一步用固定航点");
            }
            plan_t = now;
          }
          if (!plan.empty()) {
            const double dg = std::hypot(px - fgx, py - fgy);
            if (dg < std::max(0.35, g_goal_tol)) {
              ROS_INFO("A* 路径走完，到达柱子区出口（%.2f, %.2f）", px - init_x, py - init_y);
              route_i = route.size();
              g_no_escape = false;
              break;
            }
            Vec2 la = plan.back();
            for (const auto& q : plan) {
              if (std::hypot(q.x - px, q.y - py) >= 0.8) {
                la = q;
                break;
              }
            }
            g_no_escape = true;
            const Vec2 v = navVelocity(px, py, la.x, la.y);
            publishVel(v.x, v.y, cruise_z);
            ROS_INFO_THROTTLE(2.0, "A*：离出口 %.2f m，路径 %zu 点，障碍 %zu 个，出速 %.2f", dg,
                              plan.size(), g_obs.size(), std::hypot(v.x, v.y));
            break;
          }
          g_no_escape = false;
        }
        if (route_i >= route.size()) {
          ROS_INFO("到达穿环区西侧（%.2f, %.2f），开始扫方环", px - init_x, py - init_y);
          state = GATE1_SCAN;
          state_t = now;
          gate_scan_ok = 0;
          gate_retry = 0;
          resetLeg();
          break;
        }
        const double gx = init_x + route[route_i].x;
        double gy = init_y + route[route_i].y;
        // 中间航点离柱面 < 0.9 m 时沿 y 挪到最近的空位
        if (route_i + 1 < route.size()) {
          auto free_at = [&](double y) {
            for (const auto& o : g_obs) {
              if (o.r > 0.9 || std::hypot(o.x - px, o.y - py) < 0.20) continue;
              if (std::hypot(o.x - gx, o.y - y) - o.r < 0.9) return false;
            }
            return true;
          };
          if (!free_at(gy)) {
            for (int k = 1; k <= 20; ++k) {
              const double cand[2] = {gy + 0.1 * k, gy - 0.1 * k};
              bool found = false;
              for (double cy : cand) {
                if (cy < init_y - 1.5 || cy > init_y + 3.5) continue;
                if (free_at(cy)) {
                  gy = cy;
                  found = true;
                  break;
                }
              }
              if (found) break;
            }
          }
        }
        const double d = std::hypot(px - gx, py - gy);
        // 中间航点 0.7 m 内就算到，最后一个要到点
        const bool last_wp = (route_i + 1 == route.size());
        const double tol = last_wp ? std::max(0.35, g_goal_tol) : 0.7;
        if (elapsed > 25.0) {
          ROS_WARN("航点 %zu/%zu 25 s 没到（还差 %.2f m），跳到下一个", route_i + 1, route.size(), d);
        }
        const bool passed = !last_wp && px > gx + 0.1;
        if (d < tol || passed || elapsed > 25.0) {
          ROS_INFO("航点 %zu/%zu 到达（%.2f, %.2f）", route_i + 1, route.size(), px - init_x,
                   py - init_y);
          ++route_i;
          state_t = now;
          resetLeg();
          break;
        }
        const Vec2 v = navVelocity(px, py, gx, gy);
        publishVel(v.x, v.y, cruise_z);
        ROS_INFO_THROTTLE(2.0, "航点 %zu/%zu：距离 %.2f m，障碍 %zu 个，出速 %.2f",
                          route_i + 1, route.size(), d, g_obs.size(), std::hypot(v.x, v.y));
        if (!g_obs_t.isZero() && (now - g_obs_t).toSec() > 2.0) {
          ROS_WARN_THROTTLE(5.0, "障碍列表 2 s 没更新：检查 cloud 节点/话题");
        }
        break;
      }

      // 没扫到环就换个位置再扫
      case GATE1_RETRY: {
        const double gx = init_x + 7.4;
        const double gy = init_y - 0.6 + (gate_retry == 1 ? -0.4 : 0.4);
        publishPos(gx, gy, cruise_z);
        if (std::hypot(px - gx, py - gy) < 0.30 || elapsed > 10.0) {
          ROS_INFO("换到（%.2f, %.2f）重新扫方环", px - init_x, py - init_y);
          state = GATE1_SCAN;
          state_t = now;
          gate_scan_ok = 0;
        }
        break;
      }

      // 方环：x 8.5~11，环心高 1.2 m，内径 1 x 0.75
      case GATE1_SCAN: {
        publishPos(px, py, cruise_z);
        // 停稳再扫，机身倾斜时远处的点会歪
        {
          const auto& tw = g_odom.twist.twist.linear;
          if (elapsed < 10.0 && (elapsed < 1.0 || std::hypot(tw.x, tw.y) > 0.10)) break;
        }
        const GateScan s = scanGate(init_x + 8.5, init_x + 11.0,
                                    init_y + kTunnelWallY + 0.1, init_y + kDoorWallY - 0.1,
                                    gate_abs_z, init_y + kTunnelWallY + 0.1,
                                    init_y + kDoorWallY - 0.1);
        if (s.found) {
          if (gate_scan_ok == 0 || (std::fabs(s.y - gate_scan_y) < 0.15 &&
                                    std::fabs(s.x - gate_scan_x) < 0.15)) {
            if (gate_scan_ok == 0) {
              gate_scan_y = s.y;
              gate_scan_x = s.x;
            }
            ++gate_scan_ok;
          } else {
            gate_scan_ok = 1;
            gate_scan_y = s.y;
            gate_scan_x = s.x;
          }
          if (gate_scan_ok >= 3) {
            g_gate = s;
            ROS_INFO("方环：x=%.2f 开口 y=%.2f 宽 %.2f", s.x - init_x, s.y - init_y, s.width);
            state = GATE1_ALIGN;
            state_t = now;
          }
        } else {
          gate_scan_ok = 0;
        }
        if (state == GATE1_SCAN && elapsed > 10.0) {
          if (gate_retry < 2) {
            ++gate_retry;
            ROS_WARN("方环没扫到（第 %d 次），换个位置再扫", gate_retry);
            state = GATE1_RETRY;
            state_t = now;
          } else {
            ROS_WARN("方环连续 3 次扫不到，走跳关通道");
            tunnel_i = 0;
            state = TUNNEL;
            state_t = now;
            resetLeg();
          }
        }
        break;
      }

      case GATE1_ALIGN: {
        const double ax = g_gate.x - 1.1;
        const double ay = g_gate.y;
        // 机身宽 0.7 m，环宽 1.0 m，对准到横向 6 cm、高度 8 cm 内并保持 1 s
        if (std::fabs(py - ay) < 0.06 && std::fabs(px - ax) < 0.20 &&
            std::fabs(pz - gate_abs_z) < 0.08) {
          if (hold_t.isZero()) hold_t = now;
        } else {
          hold_t = ros::Time();
        }
        if ((!hold_t.isZero() && (now - hold_t).toSec() > 1.0) || elapsed > 15.0) {
          hold_t = ros::Time();
          ROS_INFO("方环对准完成（%.2f, %.2f）", px - init_x, py - init_y);
          state = GATE1_PASS;
          state_t = now;
          break;
        }
        publishPos(ax, ay, gate_abs_z);
        break;
      }

      case GATE1_PASS: {
        const double bx = g_gate.x + 0.9;
        const double by = g_gate.y;
        if (std::fabs(py - by) > 0.15) {
          ROS_WARN("穿环偏了 %.2f m，退回对准", py - by);
          state = GATE1_ALIGN;
          state_t = now;
          break;
        }
        const bool crossed = (px > g_gate.x + 0.2);
        if (std::hypot(px - bx, py - by) < 0.30 || (elapsed > 12.0 && crossed)) {
          ROS_INFO("穿过方环，到（%.2f, %.2f）", px - init_x, py - init_y);
          state = QR;
          state_t = now;
          gate_scan_ok = 0;
          gate_retry = 0;
          resetLeg();
          break;
        }
        publishPos(bx, by, gate_abs_z);
        break;
      }

      // 通道窄，用位置控制走直线
      case TUNNEL: {
        if (tunnel_i >= tunnel_path.size()) {
          ROS_INFO("经跳关通道到达视觉区");
          state = QR;
          state_t = now;
          resetLeg();
          break;
        }
        const double gx = init_x + tunnel_path[tunnel_i].x;
        const double gy = init_y + tunnel_path[tunnel_i].y;
        if (std::hypot(px - gx, py - gy) < 0.30 || elapsed > 12.0) {
          ++tunnel_i;
          state_t = now;
          break;
        }
        publishPos(gx, gy, cruise_z);
        break;
      }

      case QR:
        publishPos(init_x + kQrX, init_y + kQrY, cruise_z);
        if (g_qr_ok || elapsed > 10.0) {
          state = SURVEY;
          survey_i = 0;
          hold_t = ros::Time();
          state_t = now;
          resetLeg();
          ROS_INFO("二维码：%s", g_qr_ok ? g_qr.c_str() : "(未解出，兜底落中间)");
        }
        break;

      case SURVEY: {
        const double gx = init_x + kPadX;
        const double gy = init_y + kPadY[survey_i];
        if (std::hypot(px - gx, py - gy) > 0.3 && elapsed < 10.0) {
          const Vec2 v = navVelocity(px, py, gx, gy);
          publishVel(v.x, v.y, cruise_z);
          hold_t = ros::Time();
          break;
        }
        publishPos(gx, gy, cruise_z);
        if (hold_t.isZero()) hold_t = now;
        if ((now - hold_t).toSec() < 1.5 && elapsed < 12.0) break;

        if (!g_pad_name.empty() && std::isfinite(g_pad_dx) && std::isfinite(g_pad_dy) &&
            (now - g_pad_t).toSec() < 0.8 && std::fabs(g_pad_dx) < 0.5 &&
            std::fabs(g_pad_dy) < 0.5 && g_pad_conf > 0.35) {
          slot_name[survey_i] = g_pad_name;
          ROS_INFO("第 %d 张图：%s", survey_i + 1, g_pad_name.c_str());
        } else {
          ROS_WARN("第 %d 张图没认出来", survey_i + 1);
        }
        ++survey_i;
        hold_t = ros::Time();
        state_t = now;
        resetLeg();
        if (survey_i >= 3) {
          target_slot = 1;  // 没解出二维码就落中间
          for (int i = 0; i < 3; ++i) {
            if (g_qr_ok && slot_name[i] == g_qr) target_slot = i;
          }
          state = LAND;
          land_z = cruise_z;
          ROS_INFO("识图：%s / %s / %s → 落第 %d 张", slot_name[0].c_str(), slot_name[1].c_str(),
                   slot_name[2].c_str(), target_slot + 1);
        }
        break;
      }

      case LAND: {
        const double gx = init_x + kPadX;
        const double gy = init_y + kPadY[target_slot];
        if (!approached && std::hypot(px - gx, py - gy) > 0.3) {
          if (elapsed > 15.0) {
            publishPos(gx, gy, cruise_z);
          } else {
            const Vec2 v = navVelocity(px, py, gx, gy);
            publishVel(v.x, v.y, cruise_z);
          }
          break;
        }
        approached = true;

        // 图片边长 0.6 m：先在巡航高度对准到 10 cm 内并稳 1 s，
        // 位置控制下降（偏差 > 15 cm 暂停），接地后再切 AUTO.LAND 上锁
        const double xy_err = std::hypot(px - gx, py - gy);
        if (land_hold_t.isZero()) {
          publishPos(gx, gy, cruise_z);
          if (xy_err < 0.10) {
            if (land_settle_t.isZero()) land_settle_t = now;
            if ((now - land_settle_t).toSec() > 1.0) land_hold_t = now;
          } else {
            land_settle_t = ros::Time();
          }
          break;
        }
        if (!land_req && (pz > init_z + 0.08 || xy_err > 0.10)) {
          if (xy_err < 0.15) land_z = std::max(init_z - 0.15, land_z - 0.35 * dt);
          publishPos(gx, gy, land_z);
          break;
        }
        if (!land_req) {
          land_req = true;
          land_t = now;
          land_ok = setMode("AUTO.LAND");
          ROS_INFO("切 AUTO.LAND：%s", land_ok ? "OK" : "被拒（继续位置下压）");
        } else if (!land_ok && (now - land_t).toSec() > 2.0) {
          land_ok = setMode("AUTO.LAND");
          land_t = now;
          ROS_WARN("AUTO.LAND 重试：%s", land_ok ? "OK" : "仍被拒");
        }

        if (land_ok) {
          publishPos(gx, gy, init_z + 0.15);
          if ((now - land_t).toSec() > 4.0 || pz < init_z + 0.12) state = DONE;
        } else {
          land_z = std::max(init_z - 0.15, land_z - 0.35 * dt);
          publishPos(gx, gy, land_z);
          if (pz < init_z + 0.12) state = DONE;
        }
        break;
      }

      default:
        break;
    }
    ros::spinOnce();
    rate.sleep();
  }

  // 超时还在空中就切 AUTO.LAND
  const double air = g_odom.pose.pose.position.z - init_z;
  if (g_state.armed && air > 0.3) {
    ROS_WARN("任务结束但仍在空中（%.2f m），切 AUTO.LAND 并保持设定点 12 s", air);
    ros::Time t_exit = ros::Time::now();
    ros::Time t_try = ros::Time::now();
    while (ros::ok() && (ros::Time::now() - t_exit).toSec() < 12.0) {
      publishPos(g_odom.pose.pose.position.x, g_odom.pose.pose.position.y,
                 g_odom.pose.pose.position.z);
      if ((ros::Time::now() - t_try).toSec() > 2.0) {
        setMode("AUTO.LAND");
        t_try = ros::Time::now();
      }
      ros::spinOnce();
      rate.sleep();
    }
  }

  ROS_INFO("任务结束：二维码=%s，落图=%s", g_qr.c_str(),
           (target_slot >= 0 && target_slot < 3) ? slot_name[target_slot].c_str() : "?");
  return 0;
}
