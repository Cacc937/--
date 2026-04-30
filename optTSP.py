import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import random
import math
from typing import List, Tuple, Dict, Set
import time
from pathlib import Path
from collections import defaultdict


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
    """城市类，存储城市坐标（优化版）"""
    def __init__(self, city_id: int, x: float, y: float):
        self.id = city_id
        self.x = x
        self.y = y
    
    def distance_sq_to(self, other_city) -> float:
        """计算到另一个城市的距离平方（避免开方）"""
        dx = self.x - other_city.x
        dy = self.y - other_city.y
        return dx*dx + dy*dy

class FastTSPInstance:
    """快速TSP实例类（优化距离计算）"""
    def __init__(self, cities: List[City]):
        self.cities = cities
        self.n = len(cities)
        # 预计算距离矩阵和距离平方矩阵
        self.distance_matrix = self._calculate_distance_matrix()
        self.distance_sq_matrix = self._calculate_distance_sq_matrix()
    
    def _calculate_distance_matrix(self) -> np.ndarray:
        """计算距离矩阵"""
        n = self.n
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    dist_matrix[i][j] = math.sqrt(
                        (self.cities[i].x - self.cities[j].x)**2 + 
                        (self.cities[i].y - self.cities[j].y)**2
                    )
        return dist_matrix
    
    def _calculate_distance_sq_matrix(self) -> np.ndarray:
        """计算距离平方矩阵（避免开方）"""
        n = self.n
        dist_sq_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    dist_sq_matrix[i][j] = (
                        (self.cities[i].x - self.cities[j].x)**2 + 
                        (self.cities[i].y - self.cities[j].y)**2
                    )
        return dist_sq_matrix
    
    def get_distance(self, i: int, j: int) -> float:
        """获取两个城市间的距离（查表法）"""
        return self.distance_matrix[i][j]
    
    def get_distance_sq(self, i: int, j: int) -> float:
        """获取两个城市间的距离平方（查表法）"""
        return self.distance_sq_matrix[i][j]
    
    def total_distance_fast(self, path: List[int]) -> float:
        """快速计算路径总距离（使用预计算矩阵）"""
        total = 0.0
        n = len(path)
        for i in range(n):
            from_city = path[i]
            to_city = path[(i + 1) % n]
            total += self.distance_matrix[from_city][to_city]
        return total
    
    def total_distance_sq_fast(self, path: List[int]) -> float:
        """快速计算路径总距离平方（用于比较，避免开方）"""
        total = 0.0
        n = len(path)
        for i in range(n):
            from_city = path[i]
            to_city = path[(i + 1) % n]
            total += self.distance_sq_matrix[from_city][to_city]
        return total

class OptimizedAdaptiveCooperativeGA:
    """优化版协同-自适应混合遗传算法（集成2-opt局部搜索）"""
    
    def __init__(self, 
                 tsp_instance: FastTSPInstance,
                 # 种群参数
                 main_pop_size: int = 200,
                 sub_pop_num: int = 5,
                 sub_pop_size: int = 50,
                 # 遗传操作参数（调整：提高变异概率，增加精英保留）
                 pc_max: float = 0.85,
                 pc_min: float = 0.5,
                 pm_max: float = 0.15,        # 从0.08增加到0.15，增强探索能力
                 pm_min: float = 0.01,        # 从0.005增加到0.01
                 # 自适应参数
                 lambda_0: float = 3.0,
                 alpha: float = 0.5,
                 beta: float = 0.3,
                 # 协同参数
                 migration_interval: int = 20,
                 migration_num: int = 3,
                 migration_type: str = 'bidirectional_elite',
                 # 进化参数（调整：增加精英保留数量）
                 max_generations: int = 1500,
                 elite_keep: int = 5,         # 从2增加到5，增强精英保留
                 elite_mutation_rate: float = 0.1,  # 新增：精英轻度变异概率
                 # 局部搜索参数（新增）
                 apply_local_search: bool = True,       # 是否应用局部搜索
                 local_search_interval: int = 20,       # 局部搜索间隔
                 local_search_intensity: int = 3,       # 局部搜索强度
                 two_opt_depth: int = 3,                # 2-opt搜索深度
                 # 终止条件
                 convergence_threshold: int = 80,
                 tournament_size: int = 4,
                 use_roulette: bool = True,
                 # 性能优化参数
                 use_fast_fitness: bool = True,
                 cache_fitness: bool = True,
                 batch_calculate: bool = True
                 ):
        
        self.tsp = tsp_instance
        self.n_cities = tsp_instance.n
        
        # 种群参数
        self.main_pop_size = main_pop_size
        self.sub_pop_num = sub_pop_num
        self.sub_pop_size = sub_pop_size
        self.total_pop_size = main_pop_size + sub_pop_num * sub_pop_size
        
        # 遗传参数（已调整）
        self.pc_max = pc_max
        self.pc_min = pc_min
        self.pm_max = pm_max
        self.pm_min = pm_min
        
        # 自适应参数
        self.lambda_0 = lambda_0
        self.alpha = alpha
        self.beta = beta
        
        # 协同参数
        self.migration_interval = migration_interval
        self.migration_num = migration_num
        self.migration_type = migration_type
        
        # 进化参数（已调整）
        self.max_generations = max_generations
        self.elite_keep = elite_keep
        self.elite_mutation_rate = elite_mutation_rate
        self.convergence_threshold = convergence_threshold
        self.tournament_size = tournament_size
        self.use_roulette = use_roulette
        
        # 局部搜索参数（新增）
        self.apply_local_search = apply_local_search
        self.local_search_interval = local_search_interval
        self.local_search_intensity = local_search_intensity
        self.two_opt_depth = two_opt_depth
        
        # 性能优化参数
        self.use_fast_fitness = use_fast_fitness
        self.cache_fitness = cache_fitness
        self.batch_calculate = batch_calculate
        
        # 存储结果
        self.best_path = None
        self.best_distance = float('inf')
        self.best_fitness = 0.0
        self.generation_best_distances = []
        self.generation_avg_distances = []
        
        # 缓存
        self.fitness_cache = {}  # 个体哈希值 -> 适应度
        self.distance_cache = {}  # 个体哈希值 -> 距离
        self.probability_cache = {}  # (个体哈希, 代) -> 概率
        
        # 初始化主种群和子种群
        self.main_population = self._initialize_population(main_pop_size)
        self.sub_populations = [self._initialize_population(sub_pop_size) 
                               for _ in range(sub_pop_num)]
        
        # 统计信息
        self.stats = {
            'fitness_calculations': 0,
            'distance_calculations': 0,
            'cache_hits': 0,
            'generations_completed': 0,
            'migrations_performed': 0,
            'crossovers_performed': 0,
            'mutations_performed': 0,
            'local_search_applications': 0,  # 新增：局部搜索应用次数
            'local_search_improvements': 0,  # 新增：局部搜索改进次数
            'elite_mutations': 0             # 新增：精英变异次数
        }
        
        # 预计算初始适应度
        if cache_fitness:
            self._precalculate_fitness_all()
        
        # 计算初始种群适应度方差上限
        self.init_pop = self.main_population + [ind for sub in self.sub_populations for ind in sub]
        self.sigma_max = self._calculate_population_variance_fast(self.init_pop)
        
        # 存储每个种群的方差历史
        self.variance_history = {
            'main': [],
            'sub': [[] for _ in range(sub_pop_num)]
        }
        
        # 迁移平滑相关
        self.pc_before_migration = pc_max
        self.pm_before_migration = pm_max
        self.smooth_counter = 0
        self.epsilon = 1e-6
    
    def _get_individual_hash(self, individual: List[int]) -> int:
        """快速计算个体哈希值（用于缓存）"""
        # 使用简单的哈希，避免tuple转换开销
        h = 0
        for i, city in enumerate(individual):
            h = (h * 31 + city) & 0xFFFFFFFF
        return h
    
    def _initialize_population(self, pop_size: int) -> List[List[int]]:
        """初始化种群 - 使用numpy加速"""
        base_path = np.arange(self.n_cities)
        population = []
        
        for _ in range(pop_size):
            individual = base_path.copy()
            np.random.shuffle(individual)
            population.append(individual.tolist())
        
        return population
    
    def _calculate_distance_fast(self, individual: List[int]) -> float:
        """快速计算路径距离（使用缓存）"""
        ind_hash = self._get_individual_hash(individual)
        
        if self.cache_fitness and ind_hash in self.distance_cache:
            self.stats['cache_hits'] += 1
            return self.distance_cache[ind_hash]
        
        if self.use_fast_fitness:
            distance = self.tsp.total_distance_fast(individual)
        else:
            distance = self.tsp.total_distance(individual)
        
        self.stats['distance_calculations'] += 1
        
        if self.cache_fitness:
            self.distance_cache[ind_hash] = distance
        
        return distance
    
    def _calculate_fitness_fast(self, individual: List[int]) -> float:
        """快速计算适应度（使用缓存和距离平方避免开方）"""
        ind_hash = self._get_individual_hash(individual)
        
        if self.cache_fitness and ind_hash in self.fitness_cache:
            self.stats['cache_hits'] += 1
            return self.fitness_cache[ind_hash]
        
        # 使用距离平方的倒数进行比较，避免开方
        distance_sq = self.tsp.total_distance_sq_fast(individual)
        if distance_sq == 0:
            fitness = float('inf')
        else:
            fitness = 1.0 / distance_sq  # 使用平方的倒数
        
        self.stats['fitness_calculations'] += 1
        
        if self.cache_fitness:
            self.fitness_cache[ind_hash] = fitness
        
        return fitness
    
    def _batch_calculate_fitness(self, population: List[List[int]]) -> List[float]:
        """批量计算适应度（向量化优化）"""
        if not self.batch_calculate:
            return [self._calculate_fitness_fast(ind) for ind in population]
        
        # 批量计算距离
        distances = []
        for ind in population:
            ind_hash = self._get_individual_hash(ind)
            if self.cache_fitness and ind_hash in self.distance_cache:
                self.stats['cache_hits'] += 1
                distances.append(self.distance_cache[ind_hash])
            else:
                dist = self.tsp.total_distance_fast(ind)
                if self.cache_fitness:
                    self.distance_cache[ind_hash] = dist
                distances.append(dist)
                self.stats['distance_calculations'] += 1
        
        # 计算适应度
        fitness_values = []
        for dist in distances:
            if dist == 0:
                fitness_values.append(float('inf'))
            else:
                fitness_values.append(1.0 / dist)
        
        self.stats['fitness_calculations'] += len(population)
        
        # 更新缓存
        if self.cache_fitness:
            for i, ind in enumerate(population):
                ind_hash = self._get_individual_hash(ind)
                self.fitness_cache[ind_hash] = fitness_values[i]
        
        return fitness_values
    
    def _precalculate_fitness_all(self):
        """预计算所有个体的适应度"""
        all_individuals = self.main_population.copy()
        for sub_pop in self.sub_populations:
            all_individuals.extend(sub_pop)
        
        self._batch_calculate_fitness(all_individuals)
    
    def _calculate_population_variance_fast(self, population: List[List[int]]) -> float:
        """快速计算种群适应度方差"""
        if self.batch_calculate:
            fitness_values = self._batch_calculate_fitness(population)
        else:
            fitness_values = [self._calculate_fitness_fast(ind) for ind in population]
        
        if len(fitness_values) <= 1:
            return 0.0
        
        # 使用Welford在线算法计算方差，避免数值问题
        n = 0
        mean = 0.0
        M2 = 0.0
        
        for x in fitness_values:
            n += 1
            delta = x - mean
            mean += delta / n
            delta2 = x - mean
            M2 += delta * delta2
        
        if n < 2:
            return 0.0
        return M2 / n
    
    def _roulette_wheel_selection_fast(self, population: List[List[int]], 
                                      fitness_values: List[float], n_select: int) -> List[List[int]]:
        """快速轮盘赌选择"""
        if n_select == 0:
            return []
        
        total_fitness = sum(fitness_values)
        if total_fitness == 0 or not np.isfinite(total_fitness):
            return random.choices(population, k=n_select)
        
        # 使用numpy加速
        probabilities = np.array(fitness_values) / total_fitness
        selected_indices = np.random.choice(len(population), size=n_select, p=probabilities, replace=True)
        return [population[i] for i in selected_indices]
    
    def _tournament_selection_fast(self, population: List[List[int]], 
                                 fitness_values: List[float], n_select: int) -> List[List[int]]:
        """快速锦标赛选择"""
        selected = []
        pop_size = len(population)
        
        for _ in range(n_select):
            # 随机选择k个索引
            tournament_indices = np.random.choice(pop_size, size=min(self.tournament_size, pop_size), replace=False)
            
            # 找到适应度最大的索引
            best_idx = tournament_indices[0]
            best_fitness = fitness_values[best_idx]
            
            for idx in tournament_indices[1:]:
                if fitness_values[idx] > best_fitness:
                    best_idx = idx
                    best_fitness = fitness_values[idx]
            
            selected.append(population[best_idx])
        
        return selected
    
    def _optimized_edge_recombination_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """优化版边重组交叉（减少集合操作）"""
        n = self.n_cities
        
        def build_edge_table_fast(p1, p2):
            """快速构建邻接表"""
            edge_table = [[] for _ in range(n)]
            
            # 使用列表而不是集合，因为TSP中邻接城市数量有限
            for i in range(n):
                city = p1[i]
                left = p1[(i - 1) % n]
                right = p1[(i + 1) % n]
                
                # 去重添加
                if left not in edge_table[city]:
                    edge_table[city].append(left)
                if right not in edge_table[city]:
                    edge_table[city].append(right)
            
            for i in range(n):
                city = p2[i]
                left = p2[(i - 1) % n]
                right = p2[(i + 1) % n]
                
                if left not in edge_table[city]:
                    edge_table[city].append(left)
                if right not in edge_table[city]:
                    edge_table[city].append(right)
            
            return edge_table
        
        def erx_crossover_fast(p1, p2):
            """快速ERX交叉"""
            edge_table = build_edge_table_fast(p1, p2)
            child = [-1] * n
            used = [False] * n  # 布尔数组标记是否使用
            
            # 从随机城市开始
            current_city = p1[0]  # 固定从第一个城市开始，减少随机性开销
            child[0] = current_city
            used[current_city] = True
            
            for i in range(1, n):
                # 清理邻接表
                neighbors = edge_table[current_city]
                j = 0
                while j < len(neighbors):
                    if used[neighbors[j]]:
                        neighbors.pop(j)
                    else:
                        j += 1
                
                # 选择下一个城市
                if neighbors:
                    # 选择邻接数最少的城市
                    if len(neighbors) == 1:
                        next_city = neighbors[0]
                    else:
                        # 快速查找最小邻接数
                        min_neighbors = n + 1
                        best_city = neighbors[0]
                        
                        for city in neighbors:
                            city_neighbors = len(edge_table[city])
                            # 快速估算未使用的邻接数
                            unused_count = 0
                            for neighbor in edge_table[city]:
                                if not used[neighbor]:
                                    unused_count += 1
                                    if unused_count >= min_neighbors:
                                        break
                            
                            if unused_count < min_neighbors:
                                min_neighbors = unused_count
                                best_city = city
                                if min_neighbors == 0:
                                    break
                        
                        next_city = best_city
                else:
                    # 从未使用的城市中随机选择
                    unused_cities = [city for city in range(n) if not used[city]]
                    if unused_cities:
                        next_city = random.choice(unused_cities)
                    else:
                        break
                
                child[i] = next_city
                used[next_city] = True
                current_city = next_city
            
            return child
        
        # 生成两个子代
        child1 = erx_crossover_fast(parent1, parent2)
        child2 = erx_crossover_fast(parent2, parent1)
        
        return child1, child2
    
    def _inversion_mutation_fast(self, individual: List[int]) -> List[int]:
        """快速倒位变异"""
        n = len(individual)
        
        # 随机选择倒位区间
        start = random.randint(0, n-1)
        length = random.randint(2, min(10, n//2))  # 限制倒位长度
        
        end = (start + length) % n
        
        # 执行倒位
        mutated = individual.copy()
        
        if start <= end:
            mutated[start:end+1] = reversed(individual[start:end+1])
        else:
            # 处理环形情况
            segment = individual[start:] + individual[:end+1]
            segment.reverse()
            mutated[start:] = segment[:n-start]
            mutated[:end+1] = segment[n-start:]
        
        return mutated
    
    def _adaptive_probability_fast(self, individual: List[int], population: List[List[int]], 
                                 fitness_values: List[float], variance: float, 
                                 generation: int, is_crossover: bool) -> float:
        """快速自适应概率计算（使用缓存）"""
        ind_hash = self._get_individual_hash(individual)
        cache_key = (ind_hash, generation, is_crossover)
        
        if cache_key in self.probability_cache:
            return self.probability_cache[cache_key]
        
        # 获取个体适应度
        f_i = self._calculate_fitness_fast(individual)
        
        # 使用预计算的统计量
        f_avg = np.mean(fitness_values)
        f_max = self.best_fitness if self.best_fitness > 0 else max(fitness_values)
        
        # 计算方差调节因子
        if self.sigma_max > 0:
            sigma_ratio = variance / (self.sigma_max + self.epsilon)
        else:
            sigma_ratio = 1.0
        
        # 计算动态灵敏度系数
        t_ratio = generation / (self.max_generations + self.epsilon)
        
        if is_crossover:
            # 交叉概率公式
            lambda_t = self.lambda_0 * (1 + self.alpha * t_ratio)
            numerator = f_i - f_avg
            denominator = f_max - f_avg + self.epsilon
            
            if abs(denominator) < 1e-10:
                ratio = 0.0
            else:
                ratio = numerator / denominator
            
            # 使用近似指数计算
            if ratio > 10:
                exp_term = 0.0
            elif ratio < -10:
                exp_term = 1e10
            else:
                exp_term = math.exp(-lambda_t * ratio)
            
            base_prob = self.pc_min + (self.pc_max - self.pc_min) * exp_term
            
            # 方差调节
            if sigma_ratio < 0.3:
                base_prob *= (1 + 0.2 * (1 - sigma_ratio))
        else:
            # 变异概率公式
            lambda_t = self.lambda_0 * (1 - self.beta * t_ratio)
            numerator = f_i - f_avg
            denominator = f_max - f_avg + self.epsilon
            
            if abs(denominator) < 1e-10:
                ratio = 0.0
            else:
                ratio = numerator / denominator
            
            if ratio > 10:
                exp_term = 0.0
            elif ratio < -10:
                exp_term = 1e10
            else:
                exp_term = math.exp(-lambda_t * ratio)
            
            base_prob = self.pm_min + (self.pm_max - self.pm_min) * (1 - exp_term)
            
            # 方差调节
            if sigma_ratio < 0.3:
                base_prob *= (1 + 0.3 * (1 - sigma_ratio))
        
        # 应用迁移平滑
        if self.smooth_counter > 0:
            if is_crossover:
                base_prob = 0.7 * base_prob + 0.3 * self.pc_before_migration
            else:
                base_prob = 0.7 * base_prob + 0.3 * self.pm_before_migration
        
        # 概率钳制
        if is_crossover:
            result = max(self.pc_min, min(self.pc_max, base_prob))
        else:
            result = max(self.pm_min, min(self.pm_max, base_prob))
        
        # 缓存结果
        self.probability_cache[cache_key] = result
        
        return result
    
    def _two_opt_swap(self, route: List[int], max_iterations: int = 3) -> List[int]:
        """
        2-opt局部搜索算法
        参数:
            route: 输入路径
            max_iterations: 最大迭代次数
        返回:
            优化后的路径
        """
        n = len(route)
        best_route = route.copy()
        best_distance = self._calculate_distance_fast(best_route)
        improved = True
        iteration = 0
        
        while improved and iteration < max_iterations:
            improved = False
            iteration += 1
            
            for i in range(1, n-2):
                for j in range(i+1, n):
                    if j-i == 1:  # 相邻边，跳过
                        continue
                    
                    # 计算当前两条边的距离
                    a, b, c, d = i-1, i, j-1, j
                    # 处理环形索引
                    a_idx, b_idx = best_route[a], best_route[b]
                    c_idx, d_idx = best_route[c], best_route[d % n]
                    
                    # 当前距离
                    current_dist = (self.tsp.get_distance(a_idx, b_idx) + 
                                   self.tsp.get_distance(c_idx, d_idx))
                    
                    # 交换后的距离
                    new_dist = (self.tsp.get_distance(a_idx, c_idx) + 
                               self.tsp.get_distance(b_idx, d_idx))
                    
                    # 如果交换能减少距离
                    if new_dist < current_dist - 1e-6:  # 添加容差
                        # 执行2-opt交换
                        new_route = best_route.copy()
                        new_route[i:j] = reversed(best_route[i:j])
                        
                        new_distance = self._calculate_distance_fast(new_route)
                        
                        if new_distance < best_distance - 1e-6:
                            best_route = new_route
                            best_distance = new_distance
                            improved = True
                            self.stats['local_search_improvements'] += 1
                            break  # 找到改进就重新开始
                
                if improved:
                    break
        
        return best_route
    
    def _apply_elite_local_search(self, population: List[List[int]], 
                                fitness_values: List[float], generation: int) -> List[List[int]]:
        """
        对精英个体应用局部搜索
        参数:
            population: 当前种群
            fitness_values: 适应度值
            generation: 当前代数
        返回:
            应用局部搜索后的种群
        """
        if not self.apply_local_search:
            return population
        
        # 检查是否应该应用局部搜索
        if generation % self.local_search_interval != 0:
            return population
        
        new_population = population.copy()
        
        # 对精英个体应用局部搜索
        elite_indices = np.argsort(fitness_values)[-min(self.local_search_intensity, len(population)):]
        
        for idx in elite_indices:
            original_distance = self._calculate_distance_fast(population[idx])
            
            # 应用2-opt局部搜索
            optimized_route = self._two_opt_swap(population[idx], self.two_opt_depth)
            optimized_distance = self._calculate_distance_fast(optimized_route)
            
            if optimized_distance < original_distance - 1e-6:
                new_population[idx] = optimized_route
                self.stats['local_search_applications'] += 1
        
        return new_population
    
    def _elite_mutation(self, elites: List[List[int]]) -> List[List[int]]:
        """
        对精英个体进行轻度变异
        参数:
            elites: 精英个体列表
        返回:
            变异后的精英个体
        """
        mutated_elites = []
        
        for elite in elites:
            if random.random() < self.elite_mutation_rate:
                # 轻度变异：小范围倒位
                n = len(elite)
                if n > 4:
                    start = random.randint(0, n-4)
                    end = start + random.randint(2, 3)  # 小范围
                    mutated = elite.copy()
                    mutated[start:end+1] = reversed(elite[start:end+1])
                    mutated_elites.append(mutated)
                    self.stats['elite_mutations'] += 1
                else:
                    mutated_elites.append(elite)
            else:
                mutated_elites.append(elite)
        
        return mutated_elites
    
    def _bidirectional_elite_migration_fast(self):
        """快速双向精英迁移"""
        self.pc_before_migration = self.pc_max
        self.pm_before_migration = self.pm_max
        self.smooth_counter = 3
        
        # 主种群精英
        main_fitness = self._batch_calculate_fitness(self.main_population)
        main_elite_indices = np.argsort(main_fitness)[-self.migration_num:]
        main_elites = [self.main_population[i] for i in main_elite_indices]
        
        # 子种群精英
        all_sub_elites = []
        for i in range(self.sub_pop_num):
            sub_pop = self.sub_populations[i]
            sub_fitness = self._batch_calculate_fitness(sub_pop)
            sub_elite_idx = np.argmax(sub_fitness)
            all_sub_elites.append(sub_pop[sub_elite_idx])
        
        # 主 -> 子迁移
        for i in range(self.sub_pop_num):
            sub_pop = self.sub_populations[i]
            sub_fitness = self._batch_calculate_fitness(sub_pop)
            
            # 找到最差个体索引
            sub_worst_idx = np.argmin(sub_fitness)
            
            # 用主种群精英替换（随机选择一个）
            if main_elites:
                elite_idx = i % len(main_elites)
                sub_pop[sub_worst_idx] = main_elites[elite_idx][:]  # 使用切片拷贝
        
        # 子 -> 主迁移
        if all_sub_elites:
            main_worst_idx = np.argmin(main_fitness)
            # 随机选择一个子种群精英
            selected_elite = random.choice(all_sub_elites)
            self.main_population[main_worst_idx] = selected_elite[:]  # 使用切片拷贝
    
    def _evolve_population_fast(self, population: List[List[int]], 
                              variance: float, generation: int, pop_type: str = 'main') -> List[List[int]]:
        """快速进化一个种群（集成局部搜索和精英变异）"""
        pop_size = len(population)
        
        # 批量计算适应度
        fitness_values = self._batch_calculate_fitness(population)
        
        # 保存精英
        elite_indices = np.argsort(fitness_values)[-self.elite_keep:]
        elites = [population[i] for i in elite_indices]
        
        # 对精英进行轻度变异
        elites = self._elite_mutation(elites)
        
        # 选择父代
        if self.use_roulette:
            parents = self._roulette_wheel_selection_fast(population, fitness_values, pop_size)
        else:
            parents = self._tournament_selection_fast(population, fitness_values, pop_size)
        
        new_population = []
        
        # 批量交叉
        for i in range(0, pop_size, 2):
            if i + 1 < pop_size:
                parent1 = parents[i]
                parent2 = parents[i + 1]
                
                # 计算自适应交叉概率
                pc1 = self._adaptive_probability_fast(parent1, population, fitness_values, variance, generation, True)
                pc2 = self._adaptive_probability_fast(parent2, population, fitness_values, variance, generation, True)
                pc = (pc1 + pc2) / 2
                
                if random.random() < pc:
                    child1, child2 = self._optimized_edge_recombination_crossover(parent1, parent2)
                else:
                    child1, child2 = parent1[:], parent2[:]  # 使用切片拷贝
                
                new_population.extend([child1, child2])
            else:
                new_population.append(parents[i][:])  # 使用切片拷贝
        
        # 批量变异
        for i in range(len(new_population)):
            # 计算自适应变异概率
            pm = self._adaptive_probability_fast(new_population[i], population, fitness_values, variance, generation, False)
            
            if random.random() < pm:
                new_population[i] = self._inversion_mutation_fast(new_population[i])
        
        # 对种群应用局部搜索
        new_population = self._apply_elite_local_search(new_population, fitness_values, generation)
        
        # 保留精英（替换最差的个体）
        for i, elite in enumerate(elites):
            replace_idx = -1 - i
            if abs(replace_idx) <= len(new_population):
                new_population[replace_idx] = elite[:]  # 使用切片拷贝
        
        return new_population
    
    def _post_optimization(self, path: List[int]) -> List[int]:
        """
        后处理优化：对最终解进行深度优化
        参数:
            path: 最终路径
        返回:
            优化后的路径
        """
        if not self.apply_local_search:
            return path
        
        print("开始后处理优化...")
        original_distance = self._calculate_distance_fast(path)
        
        # 深度2-opt优化
        optimized = self._two_opt_swap(path, max_iterations=10)
        optimized_distance = self._calculate_distance_fast(optimized)
        
        improvement = original_distance - optimized_distance
        if improvement > 1e-6:
            print(f"后处理优化改进: {improvement:.2f} ({original_distance:.2f} -> {optimized_distance:.2f})")
        else:
            print("后处理优化无显著改进")
        
        return optimized
    
    def run(self, verbose: bool = True, plot_progress: bool = True):
        """运行优化版算法（集成后处理优化）"""
        start_time = time.time()
        no_improve_count = 0
        
        if verbose:
            print("=" * 60)
            print("优化版协同-自适应混合遗传算法（集成2-opt局部搜索）")
            print(f"城市数量: {self.n_cities}")
            print(f"主种群: {self.main_pop_size}，子种群: {self.sub_pop_num}×{self.sub_pop_size}")
            print(f"最大代数: {self.max_generations}")
            print(f"局部搜索: {'开启' if self.apply_local_search else '关闭'}")
            print(f"精英保留: {self.elite_keep}，精英变异率: {self.elite_mutation_rate}")
            print(f"变异概率范围: [{self.pm_min:.3f}, {self.pm_max:.3f}]")
            print("=" * 60)
        
        for gen in range(self.max_generations):
            self.stats['generations_completed'] += 1
            
            # 1. 评估所有种群并更新全局最优
            all_individuals = self.main_population.copy()
            for sub_pop in self.sub_populations:
                all_individuals.extend(sub_pop)
            
            # 批量计算适应度和距离
            fitness_values = self._batch_calculate_fitness(all_individuals)
            best_idx = np.argmax(fitness_values)
            current_best = all_individuals[best_idx]
            current_distance = self._calculate_distance_fast(current_best)
            
            # 更新全局最优
            if current_distance < self.best_distance:
                self.best_distance = current_distance
                self.best_path = current_best[:]  # 切片拷贝
                self.best_fitness = 1.0 / (current_distance * current_distance)  # 距离平方的倒数
                no_improve_count = 0
                
                if verbose and no_improve_count == 0:
                    print(f"★ 代数 {gen:4d}: 发现新最优 {current_distance:.2f}")
            else:
                no_improve_count += 1
            
            # 记录统计信息
            distances = [self._calculate_distance_fast(ind) for ind in all_individuals]
            avg_distance = np.mean(distances)
            self.generation_best_distances.append(self.best_distance)
            self.generation_avg_distances.append(avg_distance)
            
            # 2. 快速计算种群方差
            main_variance = self._calculate_population_variance_fast(self.main_population)
            self.variance_history['main'].append(main_variance)
            
            for i, sub_pop in enumerate(self.sub_populations):
                sub_variance = self._calculate_population_variance_fast(sub_pop)
                self.variance_history['sub'][i].append(sub_variance)
            
            # 3. 进化主种群
            self.main_population = self._evolve_population_fast(
                self.main_population, main_variance, gen, 'main'
            )
            
            # 4. 进化子种群
            for i in range(self.sub_pop_num):
                sub_variance = self.variance_history['sub'][i][-1]
                self.sub_populations[i] = self._evolve_population_fast(
                    self.sub_populations[i], sub_variance, gen, f'sub_{i}'
                )
            
            # 5. 周期性迁移
            if gen > 0 and gen % self.migration_interval == 0:
                if self.migration_type == 'bidirectional_elite':
                    self._bidirectional_elite_migration_fast()
                    self.stats['migrations_performed'] += 1
            
            # 进度输出
            if verbose and (gen % 100 == 0 or gen == self.max_generations - 1 or no_improve_count == 0):
                cache_hit_rate = self.stats['cache_hits'] / max(1, self.stats['cache_hits'] + self.stats['fitness_calculations'])
                print(f"代 {gen:4d}: 最优={self.best_distance:.2f}, 当前={current_distance:.2f}, "
                      f"平均={avg_distance:.2f}, 局部搜索={self.stats['local_search_improvements']}次改进")
            
            # 收敛检查
            if no_improve_count >= self.convergence_threshold:
                if verbose:
                    print(f"\n连续 {self.convergence_threshold} 代无改进，提前终止")
                break
        
        # 后处理优化
        if self.apply_local_search:
            print("\n" + "="*40)
            print("开始最终后处理优化...")
            print("="*40)
            
            original_best = self.best_distance
            self.best_path = self._post_optimization(self.best_path)
            self.best_distance = self._calculate_distance_fast(self.best_path)
            
            if self.best_distance < original_best - 1e-6:
                print(f"后处理优化改进: {original_best:.2f} -> {self.best_distance:.2f}")
        
        end_time = time.time()
        total_time = end_time - start_time
        
        if verbose:
            print("\n" + "=" * 60)
            print("算法运行完成")
            print(f"总运行时间: {total_time:.2f} 秒")
            print(f"最终最优距离: {self.best_distance:.2f}")
            print(f"收敛代数: {len(self.generation_best_distances)}")
            print(f"性能统计:")
            print(f"  适应度计算次数: {self.stats['fitness_calculations']}")
            print(f"  距离计算次数: {self.stats['distance_calculations']}")
            print(f"  缓存命中次数: {self.stats['cache_hits']}")
            print(f"  缓存命中率: {self.stats['cache_hits']/max(1, self.stats['fitness_calculations']):.1%}")
            print(f"  局部搜索应用: {self.stats['local_search_applications']}")
            print(f"  局部搜索改进: {self.stats['local_search_improvements']}")
            print(f"  精英变异次数: {self.stats['elite_mutations']}")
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
        
        # 子图3: 局部搜索改进次数
        plt.subplot(2, 2, 3)
        if hasattr(self, 'stats') and 'local_search_improvements' in self.stats:
            improvements_per_gen = [0] * len(generations)
            # 这里简化显示，实际可以记录每代的改进次数
            if len(generations) > 0:
                avg_improvements = self.stats['local_search_improvements'] / len(generations)
                improvements_per_gen = [avg_improvements] * len(generations)
            plt.plot(generations, improvements_per_gen, 'g-', linewidth=2)
            plt.xlabel('进化代数')
            plt.ylabel('局部搜索改进次数')
            plt.title('局部搜索效果')
            plt.grid(True, alpha=0.3)
        
        # 子图4: 绘制最优路径
        plt.subplot(2, 2, 4)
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
        
        plt.plot(x_coords, y_coords, 'b-o', linewidth=1.5, markersize=4, 
                markerfacecolor='red', markeredgewidth=0.5, markeredgecolor='black')
        
        # 只标记部分城市，避免过于密集
        label_interval = max(1, len(self.best_path) // 20)
        for i, city_id in enumerate(self.best_path):
            if i % label_interval == 0 or i < 3 or i >= len(self.best_path) - 3:
                city = self.tsp.cities[city_id]
                plt.text(city.x, city.y, f'{city_id}', fontsize=6, 
                        ha='center', va='center', bbox=dict(boxstyle="circle,pad=0.1", 
                        facecolor="white", edgecolor="black", alpha=0.7))
        
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        plt.title(f'最优TSP路径 (距离: {self.best_distance:.2f}, 城市数: {self.n_cities})')
        plt.grid(True, alpha=0.3)
        plt.axis('equal')

# ============================================================================
# 测试代码
# ============================================================================

def create_fast_tsp_instance(n_cities: int = 20, seed: int = 42) -> FastTSPInstance:
    """创建快速TSP实例"""
    random.seed(seed)
    np.random.seed(seed)
    
    cities = []
    for i in range(n_cities):
        x = random.uniform(0, 100)
        y = random.uniform(0, 100)
        cities.append(City(i, x, y))
    
    return FastTSPInstance(cities)

def load_tsplib_file_fast(filepath: str) -> FastTSPInstance:
    """加载TSPLIB格式文件到快速TSP实例"""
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
                    cities.append(City(city_id-1, x, y))
    
    return FastTSPInstance(cities)

def test_berlin52():
    """专门测试Berlin52问题"""
    print("Berlin52 TSP测试")
    print("="*60)
    
    try:
        filename = "berlin52.tsp"
        tsp_instance = load_tsplib_file_fast(filename)
        print(f"成功加载 {filename}: {tsp_instance.n} 个城市")
        print(f"已知最优解: 7542")
        
        # Berlin52特定参数配置
        ga = OptimizedAdaptiveCooperativeGA(
            tsp_instance=tsp_instance,
            # 种群参数
            main_pop_size=250,      # 增加主种群规模
            sub_pop_num=6,          # 增加子种群数量
            sub_pop_size=60,        # 增加子种群规模
            # 遗传参数（针对Berlin52优化）
            pc_max=0.88,
            pc_min=0.55,
            pm_max=0.12,           # Berlin52对变异敏感，适度提高
            pm_min=0.008,
            # 自适应参数
            lambda_0=2.5,          # 降低灵敏度，更稳定
            alpha=0.4,
            beta=0.25,
            # 协同参数
            migration_interval=25,
            migration_num=4,
            # 进化参数
            max_generations=2000,  # 增加代数
            elite_keep=6,          # 增加精英保留
            elite_mutation_rate=0.08,
            # 局部搜索参数
            apply_local_search=True,
            local_search_interval=15,  # 更频繁的局部搜索
            local_search_intensity=5,  # 更强的局部搜索
            two_opt_depth=5,          # 更深的2-opt搜索
            # 终止条件
            convergence_threshold=100,  # 更长的耐心
            tournament_size=5,
            use_roulette=False,         # 使用锦标赛选择
            # 性能参数
            use_fast_fitness=True,
            cache_fitness=True,
            batch_calculate=True
        )
        
        start_time = time.time()
        best_path, best_distance = ga.run(verbose=True, plot_progress=True)
        end_time = time.time()
        
        print(f"\nBerlin52测试结果:")
        print(f"找到的最优距离: {best_distance:.2f}")
        print(f"与最优解差距: {best_distance - 7542:.2f}")
        print(f"相对误差: {(best_distance - 7542) / 7542 * 100:.2f}%")
        print(f"总耗时: {end_time - start_time:.2f} 秒")
        
        return best_distance
        
    except FileNotFoundError:
        print(f"未找到文件: berlin52.tsp")
        print("使用随机52城市实例测试")
        
        tsp_random = create_fast_tsp_instance(n_cities=52, seed=52)
        
        ga = OptimizedAdaptiveCooperativeGA(
            tsp_instance=tsp_random,
            main_pop_size=250,
            sub_pop_num=6,
            sub_pop_size=60,
            max_generations=2000,
            apply_local_search=True
        )
        
        best_path, best_distance = ga.run(verbose=True, plot_progress=True)
        return best_distance

def main():
    """主测试函数"""
    print("优化版协同-自适应混合遗传算法（集成2-opt局部搜索）")
    print("="*60)
    
    # 专门测试Berlin52"
    berlin52_result = test_berlin52()
    
    # 测试其他TSPLIB文件
    tsp_files = [
        "eil51.tsp",        # 51个城市
        "st70.tsp",         # 70个城市
        "eil101.tsp",       #101个城市
    ]
    
    for filename in tsp_files:
        try:
            print(f"\n测试文件: {filename}")
            tsp_instance = load_tsplib_file_fast(filename)
            print(f"加载成功: {tsp_instance.n} 个城市")
            
            # 根据城市数调整参数
            n = tsp_instance.n
            if n <= 50:
                main_size = 200
                sub_num = 5
                sub_size = 50
                max_gen = 1500
            else:
                main_size = 250
                sub_num = 6
                sub_size = 60
                max_gen = 1800
            
            # 运行优化算法
            start_time = time.time()
            
            ga = OptimizedAdaptiveCooperativeGA(
                tsp_instance=tsp_instance,
                main_pop_size=main_size,
                sub_pop_num=sub_num,
                sub_pop_size=sub_size,
                max_generations=max_gen,
                apply_local_search=True
            )
            
            best_path, best_distance = ga.run(verbose=True, plot_progress=True)
            
            end_time = time.time()
            print(f"总耗时: {end_time - start_time:.2f} 秒")
            print(f"最优距离: {best_distance:.2f}")
            
        except FileNotFoundError:
            print(f"未找到文件: {filename}")
            continue

if __name__ == "__main__":
    main()
# optTSP.py — 优化版协同-自适应混合遗传算法（集成2-opt局部搜索），用于求解TSP问题
