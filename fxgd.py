import streamlit as st
import folium
from streamlit_folium import st_folium
from folium.plugins import Draw
import json
import os
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import nearest_points

# ====================== 页面全局配置 ======================
st.set_page_config(
    page_title="无人机航线规划与障碍物管理系统",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.title("🚁 无人机航线规划与障碍物管理系统")

# ====================== 永久配置文件 ======================
CONFIG_FILE = "obstacle_config.json"

# ====================== 初始化 ======================
SCHOOL_CENTER = [32.2341, 118.7494]

if "start_point" not in st.session_state:
    st.session_state.start_point = (32.2345, 118.7492)
if "end_point" not in st.session_state:
    st.session_state.end_point = (32.2337, 118.7496)
if "obstacles" not in st.session_state:
    st.session_state.obstacles = []
if "deployed_obstacles" not in st.session_state:
    st.session_state.deployed_obstacles = []
if "heartbeat_running" not in st.session_state:
    st.session_state.heartbeat_running = False
if "heartbeat_history" not in st.session_state:
    st.session_state.heartbeat_history = []
if "last_heartbeat_time" not in st.session_state:
    st.session_state.last_heartbeat_time = datetime.now().strftime("%H:%M:%S.%f")[:-3]
if "flight_height" not in st.session_state:
    st.session_state.flight_height = 30.0
if "safe_radius" not in st.session_state:
    st.session_state.safe_radius = 5.0
if "route_strategy" not in st.session_state:
    st.session_state.route_strategy = "向左绕行"
if "temp_obstacle" not in st.session_state:
    st.session_state.temp_obstacle = None
if "temp_obstacle_height" not in st.session_state:
    st.session_state.temp_obstacle_height = 30.0
if "map_clicked_point" not in st.session_state:
    st.session_state.map_clicked_point = None

# ====================== 保存/加载 ======================
def save_obstacles():
    data = {
        "obstacles": st.session_state.obstacles,
        "deployed_obstacles": st.session_state.deployed_obstacles,
        "start_point": st.session_state.start_point,
        "end_point": st.session_state.end_point,
        "flight_height": st.session_state.flight_height,
        "safe_radius": st.session_state.safe_radius,
        "save_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "version": "v16.0"
    }
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def load_obstacles():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        st.session_state.obstacles = data.get("obstacles", [])
        st.session_state.deployed_obstacles = data.get("deployed_obstacles", [])
        st.session_state.start_point = tuple(data.get("start_point", (32.2345, 118.7492)))
        st.session_state.end_point = tuple(data.get("end_point", (32.2337, 118.7496)))
        st.session_state.flight_height = data.get("flight_height", 30.0)
        st.session_state.safe_radius = data.get("safe_radius", 5.0)

load_obstacles()

# ====================== 动态路径规划算法 ======================
def point_in_polygon(point, polygon_coords):
    """判断点是否在多边形内部"""
    point_obj = Point(point)
    polygon = Polygon(polygon_coords)
    return point_obj.within(polygon) or point_obj.touches(polygon)

def line_intersects_polygon(line_points, polygon_coords):
    """检查线段是否与多边形相交"""
    if len(line_points) < 2 or len(polygon_coords) < 3:
        return False
    line = LineString(line_points)
    polygon = Polygon(polygon_coords)
    return line.intersects(polygon) and not line.touches(polygon)

def find_intersection_point(A, B, polygon_coords):
    """找到线段与多边形的第一个交点"""
    line = LineString([A, B])
    polygon = Polygon(polygon_coords)
    
    intersection = line.intersection(polygon)
    if intersection.is_empty:
        return None
    
    if intersection.geom_type == 'Point':
        return (intersection.y, intersection.x)
    elif intersection.geom_type == 'LineString':
        # 返回第一个交点
        first_point = intersection.coords[0]
        return (first_point[1], first_point[0])
    elif intersection.geom_type == 'MultiPoint':
        first_point = intersection.geoms[0]
        return (first_point.y, first_point.x)
    
    return None

def get_polygon_vertex_at_side(polygon_coords, A, B, side):
    """
    获取多边形在A->B方向上的左侧或右侧顶点
    side: 'left' 或 'right'
    """
    # 计算A到B的方向角
    dx = B[1] - A[1]
    dy = B[0] - A[0]
    direction_angle = np.arctan2(dy, dx)
    
    # 计算每个顶点相对于A点的角度
    vertices_with_angle = []
    for coord in polygon_coords:
        vx = coord[1] - A[1]
        vy = coord[0] - A[0]
        vertex_angle = np.arctan2(vy, vx)
        angle_diff = vertex_angle - direction_angle
        
        # 归一化到 -pi 到 pi
        if angle_diff > np.pi:
            angle_diff -= 2 * np.pi
        if angle_diff < -np.pi:
            angle_diff += 2 * np.pi
        
        vertices_with_angle.append((coord, angle_diff))
    
    # 按角度排序
    vertices_with_angle.sort(key=lambda x: x[1])
    
    if side == 'left':
        # 左侧是最小角度（正方向左侧）
        return vertices_with_angle[0][0] if vertices_with_angle else None
    else:
        # 右侧是最大角度
        return vertices_with_angle[-1][0] if vertices_with_angle else None

def find_route_with_step_by_step(A, B, obstacles, flight_height, strategy):
    """
    动态路径规划：
    从A点开始，向B点方向移动
    遇到障碍物时，根据策略向左或向右绕行
    绕过障碍物后继续向B点移动
    """
    # 只考虑高于飞行高度的障碍物
    high_obstacles = [obs for obs in obstacles if obs.get("height", 0) > flight_height]
    
    if not high_obstacles:
        return [A, B]
    
    waypoints = [A]
    current_pos = A
    current_target = B
    max_iterations = 50  # 防止无限循环
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        
        # 检查从当前位置到目标点是否会碰到障碍物
        hit_obstacle = None
        hit_point = None
        
        for obs in high_obstacles:
            if line_intersects_polygon([current_pos, current_target], obs["coords"]):
                # 找到第一个交点
                intersection = find_intersection_point(current_pos, current_target, obs["coords"])
                if intersection:
                    hit_obstacle = obs
                    hit_point = intersection
                    break
        
        if hit_obstacle is None:
            # 没有障碍物，直接到达目标点
            if current_pos != current_target:
                waypoints.append(current_target)
            break
        
        # 遇到障碍物，根据策略选择绕行方向
        if strategy == "向左绕行":
            vertex = get_polygon_vertex_at_side(hit_obstacle["coords"], current_pos, current_target, 'left')
        elif strategy == "向右绕行":
            vertex = get_polygon_vertex_at_side(hit_obstacle["coords"], current_pos, current_target, 'right')
        else:
            # 最佳航线：选择距离较短的绕行点
            left_vertex = get_polygon_vertex_at_side(hit_obstacle["coords"], current_pos, current_target, 'left')
            right_vertex = get_polygon_vertex_at_side(hit_obstacle["coords"], current_pos, current_target, 'right')
            
            if left_vertex and right_vertex:
                dist_left = np.hypot(left_vertex[0] - current_pos[0], left_vertex[1] - current_pos[1])
                dist_right = np.hypot(right_vertex[0] - current_pos[0], right_vertex[1] - current_pos[1])
                vertex = left_vertex if dist_left <= dist_right else right_vertex
            else:
                vertex = left_vertex or right_vertex
        
        if vertex is None:
            # 无法找到绕行点，直接跳到目标点
            waypoints.append(current_target)
            break
        
        # 添加绕行顶点作为途经点
        if vertex != waypoints[-1]:
            waypoints.append(vertex)
        
        # 更新当前位置为绕行顶点
        current_pos = vertex
    
    return waypoints

def compute_routes(A, B, obstacles, flight_height, safe_radius, strategy):
    """
    航线规划入口
    """
    # 只考虑高于飞行高度的障碍物
    high_obstacles = [obs for obs in obstacles if obs.get("height", 0) > flight_height]
    
    # 检查直飞是否可行
    direct_blocked = False
    for obs in high_obstacles:
        if line_intersects_polygon([A, B], obs["coords"]):
            direct_blocked = True
            break
    
    if not direct_blocked:
        return {"✈️ 直接飞跃": [A, B]}
    
    routes = {}
    
    # 向左绕行路径
    left_route = find_route_with_step_by_step(A, B, obstacles, flight_height, "向左绕行")
    routes["⬅️ 向左绕行"] = left_route
    
    # 向右绕行路径
    right_route = find_route_with_step_by_step(A, B, obstacles, flight_height, "向右绕行")
    routes["➡️ 向右绕行"] = right_route
    
    # 最佳航线（自动选择）
    best_route = find_route_with_step_by_step(A, B, obstacles, flight_height, "最佳航线")
    routes["⭐ 最佳航线"] = best_route
    
    # 根据选择的策略返回对应航线
    if strategy == "向左绕行":
        return {"⬅️ 向左绕行": routes["⬅️ 向左绕行"]}
    elif strategy == "向右绕行":
        return {"➡️ 向右绕行": routes["➡️ 向右绕行"]}
    else:
        return {"⭐ 最佳航线": routes["⭐ 最佳航线"]}

# ====================== 分页设计 ======================
tab1, tab2 = st.tabs(["🗺️ 地图与障碍物管理", "📡 飞行监控"])

# ====================== 标签页1 ======================
with tab1:
    col1, col2 = st.columns([3, 1.2])

    with col1:
        st.subheader("🗺️ 卫星地图")
        
        m = folium.Map(
            location=SCHOOL_CENTER,
            zoom_start=18,
            tiles="https://webst01.is.autonavi.com/appmaptile?style=6&x={x}&y={y}&z={z}",
            attr="© 高德地图 | © OpenStreetMap contributors"
        )

        draw = Draw(
            draw_options={
                "polygon": {
                    "shapeOptions": {
                        "color": "red",
                        "fillColor": "red",
                        "fillOpacity": 0.5
                    }
                },
                "polyline": False,
                "rectangle": False,
                "circle": False,
                "marker": False,
                "circlemarker": False
            },
            edit_options={"edit": True, "remove": True}
        )
        draw.add_to(m)

        folium.Marker(
            location=st.session_state.start_point,
            popup="✈️ 起飞点 A",
            icon=folium.Icon(color="red", icon="play", prefix="fa")
        ).add_to(m)
        folium.Marker(
            location=st.session_state.end_point,
            popup="🎯 目标点 B",
            icon=folium.Icon(color="green", icon="flag", prefix="fa")
        ).add_to(m)

        # 绘制所有已部署障碍物
        for obs in st.session_state.deployed_obstacles:
            if obs.get("height", 0) > st.session_state.flight_height:
                color = "red"
                fill_color = "red"
                status = "⚠️ 需要绕行"
            else:
                color = "orange"
                fill_color = "orange"
                status = "✓ 可直接飞跃"
            
            folium.Polygon(
                locations=obs["coords"],
                color=color,
                weight=3,
                fill=True,
                fill_color=fill_color,
                fill_opacity=0.3,
                popup=f"障碍物 {obs['id']} | 高度: {obs.get('height',0)}m | {status}"
            ).add_to(m)

        # 计算并绘制航线
        routes = compute_routes(
            st.session_state.start_point,
            st.session_state.end_point,
            st.session_state.deployed_obstacles,
            st.session_state.flight_height,
            st.session_state.safe_radius,
            st.session_state.route_strategy
        )

        route_colors = {
            "✈️ 直接飞跃": "blue",
            "⬅️ 向左绕行": "orange",
            "➡️ 向右绕行": "purple",
            "⭐ 最佳航线": "green"
        }
        
        for name, pts in routes.items():
            # 绘制航线
            folium.PolyLine(
                locations=pts,
                color=route_colors.get(name, "blue"),
                weight=4,
                opacity=0.9,
                popup=name
            ).add_to(m)
            
            # 添加小标记点（每一步的位置）
            for i, pt in enumerate(pts):
                # 起点和终点用不同标记
                if i == 0:
                    folium.CircleMarker(
                        location=pt,
                        radius=8,
                        color="red",
                        fill=True,
                        fill_color="red",
                        fill_opacity=1,
                        popup="起点 A"
                    ).add_to(m)
                elif i == len(pts) - 1:
                    folium.CircleMarker(
                        location=pt,
                        radius=8,
                        color="green",
                        fill=True,
                        fill_color="green",
                        fill_opacity=1,
                        popup="终点 B"
                    ).add_to(m)
                else:
                    # 途经点小标记
                    folium.CircleMarker(
                        location=pt,
                        radius=5,
                        color=route_colors.get(name, "blue"),
                        fill=True,
                        fill_color=route_colors.get(name, "blue"),
                        fill_opacity=0.8,
                        popup=f"途经点 {i}"
                    ).add_to(m)
                    
                    # 添加方向箭头（每隔几个点）
                    if i > 0 and i % 2 == 0:
                        prev_pt = pts[i-1]
                        angle = np.arctan2(pt[0] - prev_pt[0], pt[1] - prev_pt[1])
                        folium.RegularPolygonMarker(
                            location=pt,
                            color=route_colors.get(name, "blue"),
                            fill=True,
                            number_of_sides=3,
                            radius=6,
                            rotation=angle * 180 / np.pi
                        ).add_to(m)

        map_data = st_folium(m, width=800, height=650, key="main_map")

        if map_data and map_data.get("last_clicked"):
            clicked = map_data["last_clicked"]
            st.session_state.map_clicked_point = (clicked["lat"], clicked["lng"])
        
        if map_data and map_data.get("last_active_drawing"):
            drawing = map_data["last_active_drawing"]
            if drawing["geometry"]["type"] == "Polygon":
                coords = [(lat, lng) for lng, lat in drawing["geometry"]["coordinates"][0]]
                st.session_state.temp_obstacle = {
                    "coords": coords,
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                }

    with col2:
        # 航线规划参数
        st.subheader("✈️ 航线规划参数")
        
        flight_h = st.number_input(
            "无人机飞行高度 (m)", 
            value=st.session_state.flight_height, 
            min_value=0.0, 
            max_value=200.0,
            step=5.0,
            key="flight_height_input"
        )
        
        safe_r = st.number_input(
            "安全半径 (m)", 
            value=st.session_state.safe_radius, 
            min_value=0.0, 
            max_value=50.0,
            step=1.0,
            key="safe_radius_input"
        )
        
        st.subheader("绕行策略")
        st.caption("当遇到红色障碍物时，选择绕行方向")
        strategy = st.radio(
            "",
            options=["向左绕行", "向右绕行", "最佳航线（自动选择）"],
            index=["向左绕行", "向右绕行", "最佳航线（自动选择）"].index(st.session_state.route_strategy),
            format_func=lambda x: {
                "向左绕行": "⬅️ 向左绕行（遇到障碍物向左转）",
                "向右绕行": "➡️ 向右绕行（遇到障碍物向右转）",
                "最佳航线（自动选择）": "⭐ 最佳航线（自动选择较短路径）"
            }[x]
        )
        
        if st.button("🚀 规划航线", type="primary", use_container_width=True):
            st.session_state.flight_height = flight_h
            st.session_state.safe_radius = safe_r
            st.session_state.route_strategy = strategy
            save_obstacles()
            st.success("✅ 航线规划完成！")
            st.rerun()
        
        st.divider()
        
        # 障碍物状态统计
        total_obs = len(st.session_state.deployed_obstacles)
        high_obs = sum(1 for o in st.session_state.deployed_obstacles if o.get("height", 0) > st.session_state.flight_height)
        
        col_stat1, col_stat2 = st.columns(2)
        with col_stat1:
            st.metric("📊 总障碍物", total_obs)
        with col_stat2:
            st.metric("⚠️ 需绕行", high_obs)
        
        if high_obs > 0:
            st.warning(f"⚠️ 当前有 {high_obs} 个红色障碍物高于飞行高度，航线将自动绕行")
        else:
            st.success(f"✅ 所有 {total_obs} 个障碍物都低于飞行高度，可直接飞跃")

        st.divider()

        # A/B点设置
        st.subheader("📍 起飞点/目标点设置")
        
        if st.session_state.map_clicked_point:
            st.info(f"📍 点击位置: ({st.session_state.map_clicked_point[0]:.6f}, {st.session_state.map_clicked_point[1]:.6f})")
            
            col_a_btn, col_b_btn = st.columns(2)
            with col_a_btn:
                if st.button("✈️ 设为A点", use_container_width=True):
                    st.session_state.start_point = st.session_state.map_clicked_point
                    save_obstacles()
                    st.success("A点已更新！")
                    st.rerun()
            with col_b_btn:
                if st.button("🎯 设为B点", use_container_width=True):
                    st.session_state.end_point = st.session_state.map_clicked_point
                    save_obstacles()
                    st.success("B点已更新！")
                    st.rerun()
            st.divider()
        
        st.write("**起飞点 A**")
        a_lat = st.number_input("A纬度", value=st.session_state.start_point[0], format="%.6f", step=0.0001, key="a_lat", label_visibility="collapsed")
        a_lng = st.number_input("A经度", value=st.session_state.start_point[1], format="%.6f", step=0.0001, key="a_lng", label_visibility="collapsed")
        if st.button("✅ 确认A点", key="confirm_a", use_container_width=True):
            st.session_state.start_point = (a_lat, a_lng)
            save_obstacles()
            st.success("A点已确认！")
            st.rerun()
        
        st.write("**目标点 B**")
        b_lat = st.number_input("B纬度", value=st.session_state.end_point[0], format="%.6f", step=0.0001, key="b_lat", label_visibility="collapsed")
        b_lng = st.number_input("B经度", value=st.session_state.end_point[1], format="%.6f", step=0.0001, key="b_lng", label_visibility="collapsed")
        if st.button("✅ 确认B点", key="confirm_b", use_container_width=True):
            st.session_state.end_point = (b_lat, b_lng)
            save_obstacles()
            st.success("B点已确认！")
            st.rerun()

        st.divider()

        # 障碍物管理
        st.subheader("🚫 障碍物管理")
        
        if st.session_state.temp_obstacle:
            st.info(f"📐 新障碍物，顶点数: {len(st.session_state.temp_obstacle['coords'])}")
            temp_h = st.number_input(
                "高度 (m)", 
                value=st.session_state.temp_obstacle_height,
                min_value=0.0,
                max_value=200.0,
                step=5.0,
                key="temp_height"
            )
            
            col_add, col_cancel = st.columns(2)
            with col_add:
                if st.button("✅ 添加", use_container_width=True):
                    new_id = len(st.session_state.obstacles) + 1
                    st.session_state.obstacles.append({
                        "id": new_id,
                        "coords": st.session_state.temp_obstacle["coords"],
                        "height": temp_h,
                        "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    st.session_state.temp_obstacle_height = temp_h
                    st.session_state.temp_obstacle = None
                    save_obstacles()
                    st.success(f"✅ 障碍物 {new_id} 已添加")
                    st.rerun()
            with col_cancel:
                if st.button("❌ 取消", use_container_width=True):
                    st.session_state.temp_obstacle = None
                    st.rerun()
            st.divider()
        
        st.write(f"**📋 障碍物列表 ({len(st.session_state.obstacles)}个)**")
        
        for i, obs in enumerate(st.session_state.obstacles):
            col_del, col_id, col_h = st.columns([0.5, 1.5, 2])
            with col_del:
                if st.button("🗑️", key=f"del_{obs['id']}"):
                    st.session_state.obstacles.pop(i)
                    st.session_state.deployed_obstacles = [
                        o for o in st.session_state.deployed_obstacles 
                        if o["id"] != obs["id"]
                    ]
                    save_obstacles()
                    st.rerun()
            with col_id:
                st.write(f"障碍物 {obs['id']}")
            with col_h:
                new_h = st.number_input(
                    "m", 
                    value=obs.get("height", 30), 
                    key=f"h_{obs['id']}",
                    step=5.0,
                    label_visibility="collapsed"
                )
                if new_h != obs.get("height", 30):
                    obs["height"] = new_h
                    for deployed in st.session_state.deployed_obstacles:
                        if deployed["id"] == obs["id"]:
                            deployed["height"] = new_h
                    save_obstacles()
                    st.rerun()

        st.divider()

        # 障碍物持久化
        st.subheader("⚙️ 持久化")
        
        col_save, col_load, col_clear, col_deploy = st.columns(4)
        with col_save:
            if st.button("💾 保存", key="save_json", use_container_width=True):
                save_obstacles()
                st.success(f"已保存 {len(st.session_state.obstacles)} 个障碍物")
        with col_load:
            if st.button("📂 加载", key="load_json", use_container_width=True):
                load_obstacles()
                st.success(f"已加载 {len(st.session_state.obstacles)} 个障碍物")
                st.rerun()
        with col_clear:
            if st.button("🗑️ 清空", key="clear_all", use_container_width=True):
                st.session_state.obstacles = []
                st.session_state.deployed_obstacles = []
                save_obstacles()
                st.success("已清空所有障碍物")
                st.rerun()
        with col_deploy:
            if st.button("🚀 部署", key="deploy_all", use_container_width=True, type="primary"):
                st.session_state.deployed_obstacles = st.session_state.obstacles.copy()
                save_obstacles()
                st.success(f"已部署 {len(st.session_state.deployed_obstacles)} 个障碍物")
                st.rerun()
        
        st.info(f"📁 {CONFIG_FILE}")

# ====================== 标签页2：飞行监控 ======================
with tab2:
    st.subheader("📡 飞行监控")

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        if st.button("▶️ 开始心跳", key="start_hb", use_container_width=True):
            st.session_state.heartbeat_running = True
            st.rerun()
    with col_ctrl2:
        if st.button("⏹️ 停止心跳", key="stop_hb", use_container_width=True):
            st.session_state.heartbeat_running = False
            st.rerun()
    with col_ctrl3:
        if st.button("🗑️ 清空数据", key="clear_hb", use_container_width=True):
            st.session_state.heartbeat_history = []
            st.session_state.last_heartbeat_time = "--:--:--.---"
            st.rerun()

    st.divider()

    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.metric("📊 序列号", len(st.session_state.heartbeat_history))
    with col_stat2:
        st.success("✅ 运行中" if st.session_state.heartbeat_running else "⏸️ 已停止")
    with col_stat3:
        st.metric("⏱️ 最后心跳", st.session_state.last_heartbeat_time)

    st.divider()

    st.subheader("📋 心跳数据表")
    if st.session_state.heartbeat_running:
        new_seq = len(st.session_state.heartbeat_history)
        new_time = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        st.session_state.last_heartbeat_time = new_time
        st.session_state.heartbeat_history.append({
            "序列号": new_seq,
            "时间": new_time,
            "状态": "✅ 收到"
        })
        import time
        time.sleep(0.1)
        st.rerun()

    if st.session_state.heartbeat_history:
        df_hb = pd.DataFrame(st.session_state.heartbeat_history)
        st.dataframe(df_hb, use_container_width=True, hide_index=True)
    else:
        st.info("💡 点击「开始心跳」")

    st.divider()

    st.subheader("📈 心跳时间线图")
    if len(st.session_state.heartbeat_history) > 0:
        seq_list = [item["序列号"] for item in st.session_state.heartbeat_history]
        time_list = [datetime.strptime(item["时间"], "%H:%M:%S.%f") for item in st.session_state.heartbeat_history]
        fig, ax = plt.subplots(figsize=(12, 3))
        ax.plot(time_list, seq_list, color="#2ecc71", linewidth=2, marker='o', markersize=4)
        ax.set_title("心跳序列时间轨迹")
        ax.set_xlabel("接收时间")
        ax.set_ylabel("序列号")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    else:
        st.info("📈 启动心跳后生成")

st.markdown("---")
st.caption("🚁 无人机航线规划系统 v16.0 | 动态路径规划 | 遇到红色障碍物自动绕行 | 沿途小标记")
