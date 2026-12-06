cmake_minimum_required(VERSION 3.0.2)
project(task5)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  sensor_msgs
  nav_msgs
  mavros_msgs
  gazebo_msgs
  pcl_ros
  pcl_conversions
)
find_package(PCL REQUIRED)

catkin_package()

include_directories(${catkin_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS})
add_definitions(${PCL_DEFINITIONS})

add_executable(avoidance src/avoidance.cpp)
target_link_libraries(avoidance ${catkin_LIBRARIES})

add_executable(cloud src/cloud.cpp)
target_link_libraries(cloud ${catkin_LIBRARIES} ${PCL_LIBRARIES})

catkin_install_python(PROGRAMS scripts/vision.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(FILES scripts/color_recognize.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch templates
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
