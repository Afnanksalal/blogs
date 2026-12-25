---
title: "Getting ROS 2 Humble and Gazebo onto Ubuntu"
date: 2025-09-24
description: "The commands I use to get ROS 2 Humble, Gazebo Fortress and the usual robotics packages onto Ubuntu, with a short note on what each block does."
tags:
  - ROS 2
  - Humble
  - Gazebo
  - Robotics
  - Ubuntu
  - Linux
  - Robotics Simulation
---

If you want to do robotics, real robot or simulated, you need two things on your machine. ROS 2 is the framework that lets all the pieces of your robot talk to each other. Gazebo is the simulator where you can break your robot for free before breaking a real one.

This is the setup, start to finish, on Ubuntu.

## Fix your locale first

It sounds like a pointless step. Skip it and some packages throw weird errors later, so just do it.

Check what you have:

```bash
locale # check for UTF-8
````

If it doesn't say `en_US.UTF-8`, set it:

```bash
sudo apt update && sudo apt install locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8
locale # verify settings
```

That installs the `locales` package, generates the UTF-8 locale, applies it system wide with `update-locale`, and `export` makes it active in the terminal you're sitting in. The last `locale` should now show everything as UTF-8.

## ROS 2 Humble

You add the official ROS 2 apt repository so Ubuntu knows where to pull packages from, then install.

```bash
sudo apt install software-properties-common
sudo add-apt-repository universe
sudo apt update && sudo apt install curl -y
export ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F "tag_name" | awk -F\" '{print $4}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
sudo apt update
sudo apt upgrade
sudo apt install ros-humble-desktop
sudo apt install ros-dev-tools
source /opt/ros/humble/setup.bash
```

It looks scarier than it is. The `export` line asks GitHub for the latest version of the ROS apt source package, `curl` downloads the matching `.deb` for your Ubuntu release, and `dpkg -i` installs it, which adds the ROS 2 repo to your sources. Then `apt update` refreshes the package list and `apt upgrade` brings everything else up to date while you're at it.

`ros-humble-desktop` is the full desktop install: core libraries, dev tools and visualization tools. `ros-dev-tools` adds the extra command line tools for managing ROS projects.

The last line is the one everyone forgets. `source /opt/ros/humble/setup.bash` is what makes the ROS 2 commands visible to your shell, and you need it in every new terminal you open for ROS work.

## Gazebo

Same pattern. Add the repo, then install.

```bash
sudo apt-get update
sudo apt-get install lsb-release gnupg
sudo curl https://packages.osrfoundation.org/gazebo.gpg --output /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] https://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null
sudo apt-get update
sudo apt-get install ignition-fortress
sudo apt install ros-humble-gazebo*
```

The `curl` grabs the key apt uses to check that Gazebo's packages are legit, and the `echo "deb..."` line adds the Gazebo repo. After an update, `ignition-fortress` installs Gazebo itself. Gazebo got rebranded as Ignition, and Fortress is the release this pulls in. The naming is confusing and I've stopped fighting it.

`ros-humble-gazebo*` is the bridge. Without it ROS and Gazebo can't talk, and your robot code never makes it into the simulation.

## The rest of the toolbox

With ROS and Gazebo in place, these are the packages you'll want once you start building and controlling an actual robot:

```bash
sudo apt install ros-humble-rqt*
sudo apt install ros-humble-moveit*
sudo apt install ros-humble-joint-state-publisher*
sudo apt install ros-humble-launch-param-builder
sudo apt install ros-humble-parameter-traits
sudo apt install ros-humble-ros2-control
sudo apt install ros-humble-ros2-controllers
sudo apt install ros-humble-controller-interface
sudo apt install ros-humble-joint-trajectory-controller
sudo apt install ros-humble-joint-state-broadcaster
sudo apt install ros-humble-gripper-controllers
sudo apt install ros-humble-xacro
sudo apt install ros-humble-realtime-tools
sudo apt install ros-humble-hardware-interface
sudo apt install ros-humble-control-toolbox
sudo apt install ros-humble-filters
sudo apt install ros-humble-ros2bag
sudo apt install ros-humble-plotjuggler*
```

Yes, it's a lot of lines. The ones worth knowing about:

RQt (`ros-humble-rqt*`) is a set of GUI debugging tools, handy for watching what your robot is doing in real time. MoveIt (`ros-humble-moveit*`) is for robot arms: path planning and avoiding obstacles. ros2_control and the packages around it are the standard way to drive robot hardware, including controllers like `joint-trajectory-controller` and `joint-state-broadcaster`. XACRO (`ros-humble-xacro`) makes writing robot models less painful. Rosbag (`ros-humble-ros2bag`) and PlotJuggler (`ros-humble-plotjuggler*`) are for recording your robot's data and then staring at graphs of it.

That's everything: ROS 2 Humble for the code, Gazebo Fortress for the simulation, and enough packages to cover hardware control and data analysis. Just remember to source `setup.bash` in every new terminal, or none of it will seem to exist.
