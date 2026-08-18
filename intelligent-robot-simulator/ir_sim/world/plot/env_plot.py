import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import imageio
import platform
import shutil
from matplotlib import image

from math import cos, sin, pi
from pathlib import Path
import inspect
import matplotlib.transforms as mtransforms
from matplotlib.patches import Polygon

class env_plot:
    def __init__(self, width=10, height=10, components=dict(),  full=False, keep_path=False, map_matrix=None, offset_x = 0, offset_y=0, **kwargs):
    
        self.fig, self.ax = plt.subplots()
        
        self.width = width
        self.height = height
        self.offset_x = offset_x
        self.offset_y = offset_y

        self.color_list = ['g', 'b', 'r', 'c', 'm', 'y', 'k', 'w']
        self.components = components

        self.keep_path=keep_path
        self.map_matrix = map_matrix

        self.car_plot_list = []
        self.car_line_list = []
        self.robot_plot_list = []
        self.lidar_line_list = []
        self.car_img_show_list = []
        self.line_list = []
        self.dyna_obs_plot_list = []

        self.init_plot(**kwargs)

        if full:
            mode = platform.system()
            if mode == 'Linux':
                # mng = plt.get_current_fig_manager()
                plt.get_current_fig_manager().full_screen_toggle()
                # mng.resize(*mng.window.maxsize())
                # mng.frame.Maximize(True)

            elif mode == 'Windows':
                figManager = plt.get_current_fig_manager()
                figManager.window.showMaximized()

        # plt.rcParams['pdf.fonttype'] = 42
        # plt.rcParams['ps.fonttype'] = 42

    # draw ax
    def init_plot(self, **kwargs):
        self.ax.set_aspect('equal')
        self.ax.set_xlim(self.offset_x, self.offset_x + self.width)
        self.ax.set_ylim(self.offset_y, self.offset_y + self.height)

        # 动态适配 YAML 中的无坐标轴配置
        world_plot_config = kwargs.get('plot', {})
        if world_plot_config.get('no_axis', False):
            self.ax.axis('off')

        # self.ax.legend(loc='upper right')
        self.ax.set_xlabel("x [m]")
        self.ax.set_ylabel("y [m]")

         # car image
        current_file_frame = inspect.getfile(inspect.currentframe())
        car_image_path = Path(current_file_frame).parent / 'car0.png'
        self.init_car_img = image.imread(str(car_image_path)) 

        self.draw_static_components(**kwargs)    
        
        # if self.map_matrix is not None:
        #     # self.ax.imshow(np.flipud(self.map_matrix.T), cmap='Greys', origin='lower', extent=[0,self.width,0,self.height])
        #     self.ax.imshow(self.map_matrix.T, cmap='Greys', origin='lower', extent=[0,self.width,0,self.height])
        
        return self.ax.patches + self.ax.texts + self.ax.artists

    # draw components
    def draw_components(self, **kwargs):

        if self.components['map_matrix'] is not None:
            self.ax.imshow(self.components['map_matrix'].T, cmap='Greys', origin='lower', extent=[self.offset_x, self.offset_x+self.width, self.offset_y, self.offset_y+self.height]) 
            
        self.draw_robots(self.components['robots'], **kwargs)
        self.draw_cars(self.components['cars'], **kwargs)
        self.draw_obs_cirs(self.components['obs_circles'], **kwargs)
        self.draw_obs_lines(self.components['obs_lines'], **kwargs)
    
    def draw_static_components(self, **kwargs):

        # if self.components['map_matrix'] is not None:
        #     self.ax.imshow(self.components['map_matrix'].T, cmap='Greys', origin='lower', extent=[self.offset_x, self.offset_x+self.width, self.offset_y, self.offset_y+self.height]) 
            
        self.draw_static_obs_cirs(self.components['obs_circles'], **kwargs)
        self.draw_obs_lines(self.components['obs_lines'], **kwargs)
        self.draw_static_obs_polygons(self.components['obs_polygons'], **kwargs)

    def draw_dyna_components(self, **kwargs):
        if self.components['map_matrix'] is not None:
            self.ax.imshow(self.components['map_matrix'].T, cmap='Greys', origin='lower', extent=[self.offset_x, self.offset_x+self.width, self.offset_y, self.offset_y+self.height]) 
        
        robots = self.components.get('robots', None)
        cars = self.components.get('cars', None) 
        obs_cirs = self.components.get('obs_circles', None) 

        if robots is not None:
            self.draw_robots(robots, **kwargs)
        
        if cars is not None:
            self.draw_cars(cars, **kwargs)

        if obs_cirs is not None:
            self.draw_dyna_obs_cirs(obs_cirs, **kwargs)
        

    def draw_robots(self, robots, **kwargs):
        for robot in robots.robot_list:
            self.draw_robot(robot, **kwargs)

    def draw_cars(self, cars, **kwargs):
        
        if len(cars.car_list) > 1:
            for car, color in zip(self.car_list, self.color_list):
                self.draw_car(car, car_color=color, text=True, **kwargs)
        else:
            for car in cars.car_list:
                self.draw_car(car, **kwargs)

    def draw_static_obs_cirs(self, obs_cirs, **kwargs):

        for obs_cir in obs_cirs.obs_cir_list:
            self.draw_static_obs_cir(obs_cir, **kwargs)

    def draw_static_obs_polygons(self, obs_polygons, **kwargs):

        for obs_polygon in obs_polygons.obs_poly_list:
            self.draw_static_obs_polygon(obs_polygon, **kwargs)

    def draw_dyna_obs_cirs(self, obs_cirs, **kwargs):

        for obs_cir in obs_cirs.obs_cir_list:
            self.draw_dyna_obs_cir(obs_cir, **kwargs)

    def draw_obs_lines(self, obs_lines, **kwargs):
        
        for obs_line in obs_lines.obs_line_states:
            self.ax.plot([obs_line[0], obs_line[2]], [obs_line[1], obs_line[3]], 'k-')

    def draw_robot(self, robot, robot_color = 'g', goal_color='r', show_lidar=True, show_goal=True, show_text=True, show_traj=False, traj_type='-g', **kwargs):
        
        # 1. 注入新版高级调色板
        # color_palette = ['royalblue', 'red', 'green', 'orange', 'purple', 'yellow', 'cyan', 'magenta', 'lime', 'pink', 'brown']
        color_palette = ['royalblue', 'red', 'forestgreen', 'darkorange', 'purple', 'goldenrod', 'teal', 'deeppink', 'navy', 'crimson', 'saddlebrown']
        # 优先判断机器人自身配置，若无则根据ID智能映射分配新颜色（修复旧代码传参缺失导致颜色的问题）
        actual_robot_color = getattr(robot, 'color', color_palette[robot.id % len(color_palette)])
        if isinstance(actual_robot_color, list):
            actual_robot_color = actual_robot_color[robot.id % len(actual_robot_color)]

        plot_config = getattr(robot, 'plot', {}) if isinstance(getattr(robot, 'plot', None), dict) else {}

        # 2. 强制开启特效并对齐截图样式（屏蔽旧参数影响，确保100%复刻）
        actual_show_goal = plot_config.get('show_goal', True)
        actual_show_text = False  # 截图无文本标签，强制关闭
        actual_show_traj = show_traj   # 【修改点3：将强制开启改为由外部参数 policy_args.show_traj 动态控制】
        actual_show_arrow = plot_config.get('show_arrow', True)
        trail_alpha = plot_config.get('trail_alpha', 0.4)

        x = robot.state[0][0]
        y = robot.state[1][0]
        
        goal_x = robot.goal[0, 0]
        goal_y = robot.goal[1, 0]

        # 3. 机器人本体：去除描边(edgecolor='none')，纯色填充
        robot_circle = mpl.patches.Circle(xy=(x, y), radius = robot.radius, edgecolor='none', facecolor=actual_robot_color, zorder=3)
        
        # 【修改点1：目标点样式彻底对齐新版，去除丑陋的虚线边框，改为同色半透明纯色填充】
        goal_circle = mpl.patches.Circle(xy=(goal_x, goal_y), radius = robot.radius, edgecolor='none', facecolor=actual_robot_color, alpha=0.5, zorder=1)
        
        if actual_show_goal:
            self.ax.add_patch(goal_circle)
            if actual_show_text:
                self.ax.text(goal_x + 0.3, goal_y, 'g'+ str(robot.id), fontsize = 12, color = 'k')
            self.robot_plot_list.append(goal_circle)

        self.ax.add_patch(robot_circle)

        if actual_show_text:
            self.ax.text(x - 0.5, y, 'r'+ str(robot.id), fontsize = 10, color = 'k')

        self.robot_plot_list.append(robot_circle)

        # 4. 实现终极“盖章式”半透明堆叠拖尾特效
        if actual_show_traj:
            trail_counter = getattr(robot, 'trail_counter', 0)
            if trail_counter % 2 == 0:
                # 彻底弃用 ax.plot，每帧在当前位置画一个纯净的半透明 Circle
                trail_circle = mpl.patches.Circle(xy=(x, y), radius=robot.radius*0.8, edgecolor='none', facecolor=actual_robot_color, alpha=trail_alpha, zorder=1)
                self.ax.add_patch(trail_circle)
                # 【关键魔法】故意不将其存入 self.robot_plot_list！这样它就不受 com_cla 的清除影响，随着时间自然产生“毛毛虫”一样的重叠渐变效果。
            robot.trail_counter = trail_counter + 1

        if robot.lidar is not None and show_lidar:
            for point in robot.lidar.inter_points[:, :]:
                
                x_value = [x, point[0]]
                y_value = [y, point[1]]

                self.lidar_line_list.append(self.ax.plot(x_value, y_value, color = 'b', alpha=0.5))
        
        # 【修改点2：箭头完美对齐截图中的粗三角造型】
        # if robot.mode == 'diff' and actual_show_arrow:
        #     theta = robot.state[2][0]
        #     # 计算完美贴合圆边缘的三角形顶点（尖端凸出，底边在圆内）
        #     p1 = [x + robot.radius * 1.8 * cos(theta), y + robot.radius * 1.8 * sin(theta)]
        #     p2 = [x + robot.radius * 0.8 * cos(theta - 0.8), y + robot.radius * 0.8 * sin(theta - 0.8)]
        #     p3 = [x + robot.radius * 0.8 * cos(theta + 0.8), y + robot.radius * 0.8 * sin(theta + 0.8)]
            
        #     arrow = Polygon([p1, p2, p3], facecolor=actual_robot_color, edgecolor='none', zorder=4)
        #     self.ax.add_patch(arrow)
        #     self.robot_plot_list.append(arrow)

        if robot.mode == 'diff' and actual_show_arrow:
                    theta = robot.state[2][0]
                    
                    # 使用您指定的尺寸参数
                    arrow_length = 0.4
                    arrow_width = 0.6
                    dx = arrow_length * cos(theta)
                    dy = arrow_length * sin(theta)
                    
                    # 改用 mpl.patches.Arrow 绘制标准箭头
                    arrow = mpl.patches.Arrow(x, y, dx, dy, width=arrow_width, color=actual_robot_color, zorder=4)
                    self.ax.add_patch(arrow)
                    self.robot_plot_list.append(arrow)
           
    def draw_car(self, car, goal_color='c', goal_l=2, text=False, show_lidar=True, show_traj=False, traj_type='-g', **kwargs):

        x = car.ang_pos[0, 0]
        y = car.ang_pos[1, 0]
        r_phi=car.state[2, 0]
        # r_phi_ang = 180*r_phi/pi

        # line_rad_f = car.state[3, 0] + car.state[2, 0]
        # line_rad_b = car.state[2, 0]

        gx = car.goal[0, 0]
        gy = car.goal[1, 0]
        gdx = goal_l*cos(car.goal[2, 0])
        gdy = goal_l*sin(car.goal[2, 0])
        # self.car_line_list = []
        self.car_img_show_list = []

        # for i in range(4):

        #     if 0 < i < 3:
        #         wx = car.wheel_pos[0, i]
        #         wy = car.wheel_pos[1, i]

        #         lx0 = wx + line_length * cos(line_rad_f) / 2
        #         ly0 = wy + line_length * sin(line_rad_f) / 2

        #         lx1 = wx - line_length * cos(line_rad_f) / 2
        #         ly1 = wy - line_length * sin(line_rad_f) / 2
                
        #         self.car_line_list.append(self.ax.plot([lx0, lx1], [ly0, ly1], 'k-')) 

        #     else:
        #         wx = car.wheel_pos[0, i]
        #         wy = car.wheel_pos[1, i]

        #         lx0 = wx + line_length * cos(line_rad_b) / 2
        #         ly0 = wy + line_length * sin(line_rad_b) / 2

        #         lx1 = wx - line_length * cos(line_rad_b) / 2
        #         ly1 = wy - line_length * sin(line_rad_b) / 2

        #         self.car_line_list.append(self.ax.plot([lx0, lx1], [ly0, ly1], 'k-'))
                
        # car_rect = mpl.patches.Rectangle(xy=(x, y), width=car.length, height=car.width, angle=r_phi_ang, edgecolor=car_color, fill=False)
        goal_arrow = mpl.patches.Arrow(x=gx, y=gy, dx=gdx, dy=gdy, color=goal_color)

        # self.car_plot_list.append(car_rect)
        self.car_plot_list.append(goal_arrow)

        # self.ax.add_patch(car_rect)
        self.ax.add_patch(goal_arrow)
        
        # car image show
        
        car_img = self.ax.imshow(self.init_car_img, extent=[x, x+car.length, y, y+car.width])
        degree = car.state[2, 0] * 180 / pi
        trans_data = mtransforms.Affine2D().rotate_deg_around(x, y, degree) + self.ax.transData
        car_img.set_transform(trans_data)
        self.car_img_show_list.append(car_img)

        if text:
            self.ax.text(x - 0.5, y, 'c'+ str(car.id), fontsize = 10, color = 'k')
            self.ax.text(car.goal[0, 0] + 0.3, car.goal[1, 0], 'cg'+ str(car.id), fontsize = 12, color = 'k')

        if show_traj:
            x_list = [car.previous_state[0, 0], car.state[0, 0]]  
            y_list = [car.previous_state[1, 0], car.state[1, 0]]   
            
            self.ax.plot(x_list, y_list, traj_type)

        if car.lidar is not None and show_lidar:
            for point in car.lidar.inter_points[:, :]:
                
                x_value = [car.state[0, 0], point[0]]
                y_value = [car.state[1, 0], point[1]]

                self.lidar_line_list.append(self.ax.plot(x_value, y_value, color = 'b', alpha=0.5))

    def draw_static_obs_cir(self, obs_cir, obs_cir_color='k', **kwargs):

        if obs_cir.obs_model == 'static':

            x = obs_cir.state[0,0]
            y = obs_cir.state[1,0]
            
            obs_circle = mpl.patches.Circle(xy=(x, y), radius = obs_cir.radius, color = obs_cir_color)
            obs_circle.set_zorder(2)
            self.ax.add_patch(obs_circle)

    def draw_dyna_obs_cir(self, obs_cir, obs_cir_color='k', **kwargs):

        if obs_cir.obs_model != 'static':
            x = obs_cir.state[0,0]
            y = obs_cir.state[1,0]
            
            obs_circle = mpl.patches.Circle(xy=(x, y), radius = obs_cir.radius, color = obs_cir_color)
            obs_circle.set_zorder(2)
            self.ax.add_patch(obs_circle)

            self.dyna_obs_plot_list.append(obs_circle)

    def draw_static_obs_polygon(self, obs_polygon, obs_polygon_color='k', **kwargs):
        
        p = Polygon(obs_polygon.vertexes.T, facecolor = obs_polygon_color)
        self.ax.add_patch(p)

    # def draw_obs_line_list(self, **kwargs):
        
    #     for line in self.obs_line_list:
    #         # self.ax.plot(   line[0:2], line[2:4], 'k-')
    #         self.ax.plot( [line[0], line[2]], [line[1], line[3]], 'k-')

    def draw_vector(self, x, y, dx, dy, color='r'):
        arrow = mpl.patches.Arrow(x, y, dx, dy, width=0.2, color=color) 
        self.ax.add_patch(arrow)

    def draw_trajectory(self, traj, style='g-', label='line', show_direction=False, refresh=False, markersize=2):

        if isinstance(traj, list):
            path_x_list = [p[0, 0] for p in traj]
            path_y_list = [p[1, 0] for p in traj]

        elif isinstance(traj, np.ndarray):
            # raw*column: points * num
            path_x_list = [p[0] for p in traj.T]
            path_y_list = [p[1] for p in traj.T]
        
        line = self.ax.plot(path_x_list, path_y_list, style, label=label, markersize=markersize)

        if show_direction:

            if isinstance(traj, list):
                u_list = [cos(p[2, 0]) for p in traj]
                y_list = [sin(p[2, 0]) for p in traj]
            elif isinstance(traj, np.ndarray):
                u_list = [cos(p[2]) for p in traj.T]
                y_list = [sin(p[2]) for p in traj.T]

            # 增强轨迹向量场样式：增加比例缩放、线宽及层级参数，提升显示效果并匹配轨迹线颜色
            q = self.ax.quiver(path_x_list, path_y_list, u_list, y_list, scale=20, width=0.005, color=style[0], zorder=2)
            
            # 引入动态清除思想，让轨迹箭头随刷新逻辑被正确清除
            if refresh:
                self.line_list.append([q])

        if refresh:
            self.line_list.append(line)

    def draw_point(self, point, label='point', markersize=2, color='k'):

        point = self.ax.plot(point[0], point[1], marker='o', markersize=markersize, color=color, label=label)
        # self.ax.legend()
        return point
        
        
    def com_cla(self):
        # self.ax.patches = []
        # self.ax.texts.clear()
        # 这是修改后的正确代码
        while self.ax.texts:
            self.ax.texts[0].remove()
        
        while self.ax.images:
            self.ax.images[0].remove()

        for robot_plot in self.robot_plot_list:
            robot_plot.remove()

        for car_plot in self.car_plot_list:
            car_plot.remove()

        # for line in self.car_line_list:
        #     line.pop(0).remove()
        for line in self.line_list:
            line.pop(0).remove()

        for lidar_line in self.lidar_line_list:
            lidar_line.pop(0).remove()
        
        for car_img in self.car_img_show_list:
            car_img.remove()

        for obs in self.dyna_obs_plot_list:
            obs.remove()
            

        self.car_plot_list = []
        self.robot_plot_list = []
        self.lidar_line_list = []
        self.car_img_show_list=[]
        self.line_list = []
        self.dyna_obs_plot_list = []

    # animation method 1
    def animate(self):

        self.draw_robot_diff_list()

        return self.ax.patches + self.ax.texts + self.ax.artists

    def show_ani(self):
        ani = animation.FuncAnimation(
        self.fig, self.animate, init_func=self.init_plot, interval=100, blit=True, frames=100, save_count=100)
        plt.show()
    
    def save_ani(self, name='animation'): 
        ani = animation.FuncAnimation(
        self.fig, self.animate, init_func=self.init_plot, interval=1, blit=False, save_count=300)
        ani.save(name+'.gif', writer='pillow')

    # # animation method 2
    def save_gif_figure(self, path, i, format='png'):

        if path.exists():
            order = str(i).zfill(3)
            plt.savefig(str(path)+'/'+order+'.'+format, format=format)
        else:
            path.mkdir()
            order = str(i).zfill(3)
            plt.savefig(str(path)+'/'+order+'.'+format, format=format)

    def create_animate(self, image_path, ani_path, ani_name='animated', keep_len=30, rm_fig_path=False):

        if not ani_path.exists():
            ani_path.mkdir()

        images = list(image_path.glob('*.png'))
        images.sort()
        image_list = []
        for i, file_name in enumerate(images):

            if i == 0:
                continue

            image_list.append(imageio.imread(file_name))
            if i == len(images) - 1:
                for j in range(keep_len):
                    image_list.append(imageio.imread(file_name))

        imageio.mimsave(str(ani_path)+'/'+ ani_name+'.gif', image_list)
        print('Create animation successfully')

        if rm_fig_path:
            shutil.rmtree(image_path)

    # old             
    def point_arrow_plot(self, point, length=0.5, width=0.3, color='r'):

        px = point[0, 0]
        py = point[1, 0]
        theta = point[2, 0]

        pdx = length * cos(theta)
        pdy = length * sin(theta)

        point_arrow = mpl.patches.Arrow(x=px, y=py, dx=pdx, dy=pdy, color=color, width=width)

        self.ax.add_patch(point_arrow)

    def point_list_arrow_plot(self, point_list=[], length=0.5, width=0.3, color='r'):

        for point in point_list:
            self.point_arrow_plot(point, length=length, width=width, color=color)

    
    def point_plot(self, point, markersize=2, color="k"):
        
        if isinstance(point, tuple):
            x = point[0]
            y = point[1]
        else:
            x = point[0,0]
            y = point[1,0]
    
        self.ax.plot([x], [y], marker='o', markersize=markersize, color=color)

    # plt 
    def cla(self):
        self.ax.cla()

    def pause(self, time=0.001):
        plt.pause(time)
    
    def show(self):
        plt.show()

    # def draw_start(self, start):
    #     self.ax.plot(start[0, 0], start[1, 0], 'rx')

    # def plot_trajectory(self, robot, num_estimator, label_name = [''], color_line=['b-']):

    #     self.ax.plot(robot.state_storage_x, robot.state_storage_y, 'g-', label='trajectory')

    #     for i in range(num_estimator):
    #         self.ax.plot(robot.estimator_storage_x[i], robot.estimator_storage_y[i], color_line[i], label = label_name[i])

    #     self.ax.legend()

    # def plot_pre_tra(self, pre_traj):
    #     list_x = []
    #     list_y = []

    #     if pre_traj != None:
    #         for pre in pre_traj:
    #             list_x.append(pre[0, 0])
    #             list_y.append(pre[1, 0])
            
    #         self.ax.plot(list_x, list_y, '-b')
    
    # def draw_path(self, path_x, path_y, line='g-'):
    #     self.ax.plot(path_x, path_y, 'g-')