import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import random
import math
from typing import List, Tuple, Dict
import copy
import time
from pathlib import Path


def configure_chinese_font():
    """配置 matplotlib 中文字体，避免图表中文显示为方块或乱码。"""
    font_candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\simkai.ttf",
        r"C:\Windows\Fonts\simfang.ttf",
    ]

    for font_path in font_candidates:
        if Path(font_path).exists():
            fm.fontManager.addfont(font_path)
            font_name = fm.FontProperties(fname=font_path).get_name()
            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False
            return

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "KaiTi",
        "FangSong",
    ]
    plt.rcParams["axes.unicode_minus"] = False


configure_chinese_font()

class City:
    """城市类，存储城市坐标"""
    def __init__(self, city_id: int, x: float, y: float):
        self.id = city_id
        self.x = x
        self.y = y
    
    def distance_to(self, other_city) -> float:
        """计算到另一个城市的欧氏距离"""
        return math.sqrt((self.x - other_city.x)**2 + (self.y - other_city.y)**2)

class TSPInstance:
    """TSP实例类"""
    def __init__(self, cities: List[City]):
        self.cities = cities
        self.n = len(cities)
        # 预计算距离矩阵
        self.distance_matrix = self._calculate_distance_matrix()
    
    def _calculate_distance_matrix(self) -> np.ndarray:
        """计算距离矩阵"""
        n = self.n
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    dist_matrix[i][j] = self.cities[i].distance_to(self.cities[j])
        return dist_matrix
    
    def get_distance(self, i: int, j: int) -> float:
        """获取两个城市间的距离"""
        return self.distance_matrix[i][j]
    
    def total_distance(self, path: List[int]) -> float:
        """计算路径总距离"""
        total = 0.0
        for i in range(len(path)):
            from_city = path[i]
            to_city = path[(i + 1) % len(path)]  # 循环回到起点
            total += self.get_distance(from_city, to_city)
        return total

class AdaptiveCooperativeGA:
    """协同-自适应混合遗传算法"""
    
    def __init__(self, 
                 tsp_instance: TSPInstance,
                 # 种群参数
                 main_pop_size: int = 200,      # 主种群规模
                 sub_pop_num: int = 4,          # 子种群数量
                 sub_pop_size: int = 50,        # 每个子种群规模
                 # 遗传操作参数
                 pc_init: float = 0.8,         # 初始交叉概率
                 pm_init: float = 0.1,         # 初始变异概率
                 # 自适应参数
                 k1: float = 1.0,              # 优质个体交叉概率调节系数
                 k2: float = 3.0,              # 劣质个体交叉概率调节系数
                 k3: float = 1.0,              # 优质个体变异概率调节系数
                 k4: float = 3.0,              # 劣质个体变异概率调节系数
                 # 协同参数
                 migration_interval: int = 30,  # 迁移间隔代数
                 migration_num: int = 5,       # 每次迁移个体数
                 # 进化参数
                 max_generations: int = 1000,  # 最大进化代数
                 elite_keep: int = 3,          # 精英保留数量
                 # 终止条件
                 convergence_threshold: int = 50,  # 连续无改进代数阈值
                 tournament_size: int = 3,     # 锦标赛选择规模
                 use_roulette: bool = False     # 是否使用轮盘赌选择
                 ):
        
        self.tsp = tsp_instance
        self.n_cities = tsp_instance.n
        
        # 种群参数
        self.main_pop_size = main_pop_size
        self.sub_pop_num = sub_pop_num
        self.sub_pop_size = sub_pop_size
        self.total_pop_size = main_pop_size + sub_pop_num * sub_pop_size
        
        # 遗传参数
        self.pc_init = pc_init
        self.pm_init = pm_init
        
        # 自适应参数
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.k4 = k4
        
        # 协同参数
        self.migration_interval = migration_interval
        self.migration_num = migration_num
        
        # 进化参数
        self.max_generations = max_generations
        self.elite_keep = elite_keep
        self.convergence_threshold = convergence_threshold
        self.tournament_size = tournament_size
        self.use_roulette = use_roulette
        
        # 存储结果
        self.best_path = None
        self.best_distance = float('inf')
        self.best_fitness = 0.0
        self.generation_best_distances = []
        self.generation_avg_distances = []
        
        # 初始化主种群和子种群
        self.main_population = self._initialize_population(main_pop_size)
        self.sub_populations = [self._initialize_population(sub_pop_size) 
                               for _ in range(sub_pop_num)]
        
        # 计算初始种群适应度方差上限
        self.init_pop = self.main_population + [ind for sub in self.sub_populations for ind in sub]
        self.sigma_max = self._calculate_population_variance(self.init_pop)
        
        # 存储每个种群的方差历史
        self.variance_history = {
            'main': [],
            'sub': [[] for _ in range(sub_pop_num)]
        }
        
    def _initialize_population(self, pop_size: int) -> List[List[int]]:
        """初始化种群 - 随机生成有效排列"""
        population = []
        base_path = list(range(self.n_cities))
        
        for _ in range(pop_size):
            # 随机打乱生成排列
            individual = base_path.copy()
            random.shuffle(individual)
            population.append(individual)
        
        return population
    
    def _calculate_fitness(self, individual: List[int]) -> float:
        """计算适应度 - 路径长度的倒数"""
        distance = self.tsp.total_distance(individual)
        if distance == 0:
            return float('inf')
        return 1.0 / distance
    
    def _calculate_population_variance(self, population: List[List[int]]) -> float:
        """计算种群适应度方差"""
        fitness_values = [self._calculate_fitness(ind) for ind in population]
        avg_fitness = np.mean(fitness_values)
        variance = np.mean([(f - avg_fitness) ** 2 for f in fitness_values])
        return variance
    
    def _roulette_wheel_selection(self, population: List[List[int]], 
                                 fitness_values: List[float], n_select: int) -> List[List[int]]:
        """轮盘赌选择"""
        total_fitness = sum(fitness_values)
        if total_fitness == 0:
            # 如果所有适应度都为0，随机选择
            return random.choices(population, k=n_select)
        
        probabilities = [f / total_fitness for f in fitness_values]
        selected_indices = np.random.choice(len(population), size=n_select, p=probabilities, replace=True)
        return [population[i] for i in selected_indices]
    
    def _tournament_selection(self, population: List[List[int]], 
                            fitness_values: List[float], n_select: int) -> List[List[int]]:
        """锦标赛选择"""
        selected = []
        for _ in range(n_select):
            # 随机选择k个个体进行比赛
            tournament_indices = random.sample(range(len(population)), min(self.tournament_size, len(population)))
            tournament_fitness = [fitness_values[i] for i in tournament_indices]
            winner_idx = tournament_indices[np.argmax(tournament_fitness)]
            selected.append(population[winner_idx])
        return selected
    
    def _order_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """顺序交叉(OX)"""
        n = len(parent1)
        
        # 随机选择两个切点
        start, end = sorted(random.sample(range(n), 2))
        
        def ox_crossover(p1, p2):
            # 创建子代，初始为-1
            child = [-1] * n
            
            # 从p1继承片段
            for i in range(start, end + 1):
                child[i] = p1[i]
            
            # 从p2填充剩余位置
            p2_pos = (end + 1) % n
            child_pos = p2_pos
            
            # 遍历p2（从end+1开始，环形）
            for _ in range(n - (end - start + 1)):
                # 找到p2中下一个不在child中的城市
                while p2[p2_pos] in child:
                    p2_pos = (p2_pos + 1) % n
                
                # 将城市放入child
                child[child_pos] = p2[p2_pos]
                child_pos = (child_pos + 1) % n
            
            return child
        
        # 生成两个子代
        child1 = ox_crossover(parent1, parent2)
        child2 = ox_crossover(parent2, parent1)
        
        return child1, child2
    
    def _inversion_mutation(self, individual: List[int]) -> List[int]:
        """倒位变异"""
        n = len(individual)
        
        # 如果不需要变异，直接返回
        if random.random() > 0.5:  # 50%的概率执行倒位
            return individual
        
        # 随机选择倒位区间
        start, end = sorted(random.sample(range(n), 2))
        
        # 执行倒位
        mutated = individual.copy()
        mutated[start:end+1] = reversed(individual[start:end+1])
        
        return mutated
    
    def _swap_mutation(self, individual: List[int]) -> List[int]:
        """交换变异（备用）"""
        n = len(individual)
        i, j = random.sample(range(n), 2)
        
        mutated = individual.copy()
        mutated[i], mutated[j] = mutated[j], mutated[i]
        
        return mutated
    
    def _adaptive_probability(self, fitness: float, avg_fitness: float, 
                            variance: float, is_crossover: bool) -> float:
        """计算自适应概率"""
        if self.sigma_max == 0:
            sigma_ratio = 0
        else:
            sigma_ratio = (self.sigma_max - variance) / self.sigma_max
        
        if is_crossover:
            p_init = self.pc_init
            k_good = self.k1
            k_bad = self.k2
        else:
            p_init = self.pm_init
            k_good = self.k3
            k_bad = self.k4
        
        if fitness >= avg_fitness:
            # 优质个体
            k = k_good
        else:
            # 劣质个体
            k = k_bad
        
        # 防止指数爆炸
        sigma_ratio = max(-10, min(10, sigma_ratio))
        
        return p_init * math.exp(-k * sigma_ratio)
    
    def _evolve_population(self, population: List[List[int]], 
                          variance: float, generation: int) -> List[List[int]]:
        """进化一个种群"""
        pop_size = len(population)
        
        # 计算适应度
        fitness_values = [self._calculate_fitness(ind) for ind in population]
        avg_fitness = np.mean(fitness_values)
        
        # 保存精英
        elite_indices = np.argsort(fitness_values)[-self.elite_keep:]
        elites = [population[i] for i in elite_indices]
        
        # 选择父代
        if self.use_roulette:
            parents = self._roulette_wheel_selection(population, fitness_values, pop_size)
        else:
            parents = self._tournament_selection(population, fitness_values, pop_size)
        
        new_population = []
        
        # 交叉
        for i in range(0, pop_size, 2):
            if i + 1 < pop_size:
                parent1 = parents[i]
                parent2 = parents[i + 1]
                
                # 计算自适应交叉概率
                p_c1 = self._adaptive_probability(fitness_values[i], avg_fitness, variance, True)
                p_c2 = self._adaptive_probability(fitness_values[i + 1], avg_fitness, variance, True)
                p_c = (p_c1 + p_c2) / 2
                
                if random.random() < p_c:
                    child1, child2 = self._order_crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()
                
                new_population.extend([child1, child2])
            else:
                new_population.append(parents[i].copy())
        
        # 变异
        for i in range(len(new_population)):
            fitness_i = self._calculate_fitness(new_population[i])
            
            # 计算自适应变异概率
            p_m = self._adaptive_probability(fitness_i, avg_fitness, variance, False)
            
            if random.random() < p_m:
                new_population[i] = self._inversion_mutation(new_population[i])
        
        # 保留精英
        new_population[-self.elite_keep:] = elites
        
        return new_population
    
    def _migrate_individuals(self):
        """种群间迁移 - 精英迁移，替换最差个体"""
        # 从每个子种群选择精英迁移到主种群
        for sub_idx, sub_pop in enumerate(self.sub_populations):
            # 计算子种群适应度
            sub_fitness = [self._calculate_fitness(ind) for ind in sub_pop]
            
            # 选择精英个体
            elite_indices = np.argsort(sub_fitness)[-self.migration_num:]
            migrants = [sub_pop[i] for i in elite_indices]
            
            # 计算主种群适应度
            main_fitness = [self._calculate_fitness(ind) for ind in self.main_population]
            
            # 找到主种群中最差的个体索引
            worst_indices = np.argsort(main_fitness)[:self.migration_num]
            
            # 替换最差个体
            for i, idx in enumerate(worst_indices):
                if i < len(migrants):
                    self.main_population[idx] = migrants[i].copy()
            
            # 可选：从主种群迁移到子种群（多样性注入）
            if random.random() < 0.3:  # 30%的概率执行
                # 从主种群选择随机个体
                random_migrants = random.sample(self.main_population, min(self.migration_num, len(self.main_population)))
                
                # 找到子种群中最差的个体
                sub_worst_indices = np.argsort(sub_fitness)[:len(random_migrants)]
                
                # 替换
                for i, idx in enumerate(sub_worst_indices):
                    if i < len(random_migrants):
                        sub_pop[idx] = random_migrants[i].copy()
                
                self.sub_populations[sub_idx] = sub_pop
    
    def run(self, verbose: bool = True, plot_progress: bool = True):
        """运行算法"""
        start_time = time.time()
        no_improve_count = 0
        
        if verbose:
            print("=" * 60)
            print("协同-自适应混合遗传算法启动")
            print(f"城市数量: {self.n_cities}")
            print(f"主种群: {self.main_pop_size}，子种群: {self.sub_pop_num}×{self.sub_pop_size}")
            print(f"最大代数: {self.max_generations}")
            print("=" * 60)
        
        for gen in range(self.max_generations):
            # 1. 评估所有种群并更新全局最优
            all_individuals = self.main_population.copy()
            for sub_pop in self.sub_populations:
                all_individuals.extend(sub_pop)
            
            # 找到当前代最优
            best_idx = np.argmax([self._calculate_fitness(ind) for ind in all_individuals])
            current_best = all_individuals[best_idx]
            current_distance = self.tsp.total_distance(current_best)
            current_fitness = 1.0 / current_distance if current_distance > 0 else float('inf')
            
            # 更新全局最优
            if current_distance < self.best_distance:
                self.best_distance = current_distance
                self.best_path = current_best.copy()
                self.best_fitness = current_fitness
                no_improve_count = 0
            else:
                no_improve_count += 1
            
            # 记录统计信息
            avg_distance = np.mean([self.tsp.total_distance(ind) for ind in all_individuals])
            self.generation_best_distances.append(self.best_distance)
            self.generation_avg_distances.append(avg_distance)
            
            # 2. 计算每个种群的方差
            main_variance = self._calculate_population_variance(self.main_population)
            self.variance_history['main'].append(main_variance)
            
            for i, sub_pop in enumerate(self.sub_populations):
                sub_variance = self._calculate_population_variance(sub_pop)
                self.variance_history['sub'][i].append(sub_variance)
            
            # 3. 进化主种群
            self.main_population = self._evolve_population(
                self.main_population, main_variance, gen
            )
            
            # 4. 进化子种群
            for i in range(self.sub_pop_num):
                sub_variance = self.variance_history['sub'][i][-1]
                self.sub_populations[i] = self._evolve_population(
                    self.sub_populations[i], sub_variance, gen
                )
            
            # 5. 周期性迁移
            if gen > 0 and gen % self.migration_interval == 0:
                self._migrate_individuals()
            
            # 进度输出
            if verbose and (gen % 50 == 0 or gen == self.max_generations - 1):
                print(f"代数 {gen:4d}: 最优距离 = {self.best_distance:.2f}, "
                      f"当前最优 = {current_distance:.2f}, "
                      f"平均距离 = {avg_distance:.2f}, "
                      f"主种群方差 = {main_variance:.6f}")
            
            # 收敛检查
            if no_improve_count >= self.convergence_threshold:
                if verbose:
                    print(f"\n连续 {self.convergence_threshold} 代无改进，提前终止")
                break
        
        end_time = time.time()
        
        if verbose:
            print("\n" + "=" * 60)
            print("算法运行完成")
            print(f"总运行时间: {end_time - start_time:.2f} 秒")
            print(f"最终最优距离: {self.best_distance:.2f}")
            print(f"最优路径: {self.best_path[:10]}..." if len(self.best_path) > 10 else f"最优路径: {self.best_path}")
            print("=" * 60)
        
        # 绘制收敛曲线
        if plot_progress:
            self._plot_convergence()
            
        return self.best_path, self.best_distance
    
    def _plot_convergence(self):
        """绘制收敛曲线"""
        plt.figure(figsize=(12, 8))
        
        # 子图1: 距离收敛曲线
        plt.subplot(2, 2, 1)
        generations = list(range(len(self.generation_best_distances)))
        plt.plot(generations, self.generation_best_distances, 'b-', linewidth=2, label='最优距离')
        plt.plot(generations, self.generation_avg_distances, 'r--', linewidth=1, label='平均距离')
        plt.xlabel('进化代数')
        plt.ylabel('路径距离')
        plt.title('算法收敛曲线')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 子图2: 种群方差曲线
        plt.subplot(2, 2, 2)
        plt.plot(generations, self.variance_history['main'], 'b-', linewidth=2, label='主种群方差')
        for i in range(self.sub_pop_num):
            plt.plot(generations, self.variance_history['sub'][i], '--', linewidth=1, 
                    label=f'子种群{i+1}方差', alpha=0.7)
        plt.xlabel('进化代数')
        plt.ylabel('适应度方差')
        plt.title('种群多样性变化')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 子图3: 绘制最优路径
        plt.subplot(2, 2, (3, 4))
        self._plot_optimal_path()
        
        plt.tight_layout()
        plt.show()
    
    def _plot_optimal_path(self):
        """绘制最优路径"""
        if self.best_path is None:
            print("无最优路径可绘制")
            return
        
        # 获取城市坐标
        x_coords = [self.tsp.cities[i].x for i in self.best_path]
        y_coords = [self.tsp.cities[i].y for i in self.best_path]
        
        # 添加起点形成闭环
        x_coords.append(x_coords[0])
        y_coords.append(y_coords[0])
        
        plt.plot(x_coords, y_coords, 'b-o', linewidth=1.5, markersize=6, 
                markerfacecolor='red', markeredgewidth=1, markeredgecolor='black')
        
        # 标记城市编号
        for i, city_id in enumerate(self.best_path):
            city = self.tsp.cities[city_id]
            plt.text(city.x, city.y, f'{city_id}', fontsize=8, 
                    ha='center', va='center', bbox=dict(boxstyle="circle,pad=0.3", 
                    facecolor="white", edgecolor="black", alpha=0.7))
        
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.title(f'最优TSP路径 (距离: {self.best_distance:.2f})')
        plt.grid(True, alpha=0.3)
        plt.axis('equal')

# ============================================================================
# 测试代码和示例
# ============================================================================

def create_random_tsp_instance(n_cities: int = 20, seed: int = 42) -> TSPInstance:
    """创建随机TSP实例"""
    random.seed(seed)
    np.random.seed(seed)
    
    cities = []
    for i in range(n_cities):
        x = random.uniform(0, 100)
        y = random.uniform(0, 100)
        cities.append(City(i, x, y))
    
    return TSPInstance(cities)

def load_tsplib_file(filepath: str) -> TSPInstance:
    """加载TSPLIB格式文件（标准TSP测试集）"""
    cities = []
    reading_coords = False
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            
            if line.startswith("NODE_COORD_SECTION"):
                reading_coords = True
                continue
            elif line.startswith("EOF"):
                break
            
            if reading_coords and line:
                parts = line.split()
                if len(parts) >= 3:
                    city_id = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    cities.append(City(city_id-1, x, y))  # 转换为0-based索引
    
    return TSPInstance(cities)

def main():
    """主函数：演示算法使用"""
    
    # 方法1: 使用随机生成的TSP实例
    print("=== 测试1: 随机生成的20城市TSP问题 ===")
    random.seed(42)
    
    # 创建随机TSP实例
    tsp_random = create_random_tsp_instance(n_cities=20, seed=42)
    
    # 初始化算法
    ga = AdaptiveCooperativeGA(
        tsp_instance=tsp_random,
        main_pop_size=100,
        sub_pop_num=3,
        sub_pop_size=30,
        pc_init=0.85,
        pm_init=0.15,
        k1=0.8, k2=2.5, k3=0.5, k4=2.0,
        migration_interval=25,
        migration_num=2,
        max_generations=500,
        convergence_threshold=30,
        use_roulette=True
    )
    
    # 运行算法
    best_path, best_distance = ga.run(verbose=True, plot_progress=True)
    
    # 方法2: 加载标准TSPLIB实例（如果文件存在）
    print("\n=== 测试2: 标准TSPLIB实例（如果可用）===")
    
    # 这里是一些常见的TSPLIB文件名
    tsp_files = [
        "berlin52.tsp",     # 52个城市
        "eil51.tsp",        # 51个城市
        "st70.tsp",         # 70个城市
        "eil76.tsp",        # 76个城市
        "kroA100.tsp",      # 100个城市
    ]
    
    for filename in tsp_files:
        try:
            tsp_standard = load_tsplib_file(filename)
            print(f"\n成功加载 {filename}: {tsp_standard.n} 个城市")
            
            # 运行算法
            ga_std = AdaptiveCooperativeGA(
                tsp_instance=tsp_standard,
                main_pop_size=150,
                sub_pop_num=4,
                sub_pop_size=40,
                max_generations=800,
                convergence_threshold=50
            )
            
            best_path_std, best_dist_std = ga_std.run(verbose=True, plot_progress=True)
            break
            
        except FileNotFoundError:
            print(f"未找到文件 {filename}，尝试下一个...")
            continue
    else:
        print("未找到任何TSPLIB文件，跳过标准测试")
        
        # 如果没有TSPLIB文件，使用另一个随机实例
        print("\n=== 使用另一个随机实例进行测试 ===")
        tsp_random2 = create_random_tsp_instance(n_cities=30, seed=123)
        
        ga2 = AdaptiveCooperativeGA(
            tsp_instance=tsp_random2,
            main_pop_size=120,
            sub_pop_num=4,
            sub_pop_size=35,
            max_generations=600
        )
        
        best_path2, best_dist2 = ga2.run(verbose=True, plot_progress=True)

if __name__ == "__main__":
    main()
