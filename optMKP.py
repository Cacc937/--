import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import random
import math
from typing import List, Tuple, Dict, Set, Optional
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


class KnapsackItem:
    """背包物品类"""
    def __init__(self, item_id: int, weight: float, value: float):
        self.id = item_id
        self.weight = weight
        self.value = value
        self.value_weight_ratio = value / weight if weight > 0 else float('inf')


class KnapsackInstance:
    """0-1背包问题实例类"""
    def __init__(self, items: List[KnapsackItem], capacity: float):
        self.items = items
        self.n = len(items)
        self.capacity = capacity
        
        # 预计算物品信息
        self.weights = np.array([item.weight for item in items])
        self.values = np.array([item.value for item in items])
        self.value_weight_ratios = np.array([item.value_weight_ratio for item in items])
        
        # 按价值重量比降序排序的索引
        self.sorted_indices = np.argsort(-self.value_weight_ratios)
    
    def calculate_total_value(self, solution: List[int]) -> float:
        """计算解的总价值（二进制表示）"""
        return np.dot(self.values, solution)
    
    def calculate_total_weight(self, solution: List[int]) -> float:
        """计算解的总重量（二进制表示）"""
        return np.dot(self.weights, solution)
    
    def is_feasible(self, solution: List[int]) -> bool:
        """检查解是否可行（不超过容量）"""
        return self.calculate_total_weight(solution) <= self.capacity
    
    def get_fitness(self, solution: List[int]) -> float:
        """计算适应度，惩罚不可行解"""
        total_weight = self.calculate_total_weight(solution)
        total_value = self.calculate_total_value(solution)
        
        if total_weight <= self.capacity:
            return total_value
        else:
            # 惩罚不可行解：价值减去超重惩罚
            penalty = 1000 * (total_weight - self.capacity) / self.capacity
            return max(0, total_value - penalty)
    
    def repair_solution(self, solution: List[int]) -> List[int]:
        """修复不可行解：移除物品直到可行"""
        repaired = solution.copy()
        total_weight = self.calculate_total_weight(repaired)
        
        if total_weight <= self.capacity:
            return repaired
        
        # 按价值重量比升序移除物品（先移除性价比低的）
        while total_weight > self.capacity and any(repaired):
            # 找到当前解中价值重量比最低的物品
            min_ratio = float('inf')
            min_idx = -1
            
            for i in range(self.n):
                if repaired[i] == 1:
                    ratio = self.value_weight_ratios[i]
                    if ratio < min_ratio:
                        min_ratio = ratio
                        min_idx = i
            
            if min_idx >= 0:
                repaired[min_idx] = 0
                total_weight -= self.weights[min_idx]
            else:
                break
        
        return repaired
    
    def greedy_repair(self, solution: List[int]) -> List[int]:
        """贪心修复：移除低价值重量比的物品，添加高价值重量比的物品"""
        repaired = solution.copy()
        total_weight = self.calculate_total_weight(repaired)
        
        # 先修复超重问题
        if total_weight > self.capacity:
            # 按价值重量比升序移除物品
            for idx in np.argsort(self.value_weight_ratios):
                if repaired[idx] == 1:
                    repaired[idx] = 0
                    total_weight -= self.weights[idx]
                    if total_weight <= self.capacity:
                        break
        
        # 尝试添加高价值重量比的物品
        for idx in self.sorted_indices:
            if repaired[idx] == 0:
                if total_weight + self.weights[idx] <= self.capacity:
                    repaired[idx] = 1
                    total_weight += self.weights[idx]
        
        return repaired
    
    def get_best_possible_value(self) -> float:
        """获取理论最优值（松弛上界）"""
        # 使用分数背包的上界
        remaining_capacity = self.capacity
        total_value = 0.0
        
        for idx in self.sorted_indices:
            if remaining_capacity <= 0:
                break
                
            if self.weights[idx] <= remaining_capacity:
                total_value += self.values[idx]
                remaining_capacity -= self.weights[idx]
            else:
                # 分数部分
                fraction = remaining_capacity / self.weights[idx]
                total_value += self.values[idx] * fraction
                break
        
        return total_value


class OptimizedAdaptiveCooperativeGA_Knapsack:
    """优化版协同-自适应混合遗传算法（用于0-1背包问题）"""
    
    def __init__(self, 
                 knapsack_instance: KnapsackInstance,
                 # 种群参数
                 main_pop_size: int = 100,
                 sub_pop_num: int = 4,
                 sub_pop_size: int = 30,
                 # 遗传操作参数
                 pc_max: float = 0.85,
                 pc_min: float = 0.5,
                 pm_max: float = 0.15,
                 pm_min: float = 0.01,
                 # 自适应参数
                 lambda_0: float = 3.0,
                 alpha: float = 0.5,
                 beta: float = 0.3,
                 # 协同参数
                 migration_interval: int = 20,
                 migration_num: int = 3,
                 migration_type: str = 'bidirectional_elite',
                 # 进化参数
                 max_generations: int = 1000,
                 elite_keep: int = 5,
                 elite_mutation_rate: float = 0.1,
                 # 局部搜索参数
                 apply_local_search: bool = True,
                 local_search_interval: int = 20,
                 local_search_intensity: int = 3,
                 # 修复参数
                 repair_solutions: bool = True,
                 repair_method: str = 'greedy',  # 'greedy' or 'simple'
                 # 终止条件
                 convergence_threshold: int = 80,
                 tournament_size: int = 4,
                 use_roulette: bool = True,
                 # 性能优化参数
                 use_fast_fitness: bool = True,
                 cache_fitness: bool = True,
                 batch_calculate: bool = True
                 ):
        
        # 统计信息
        self.stats = {
            'fitness_calculations': 0,
            'value_calculations': 0,
            'weight_calculations': 0,
            'cache_hits': 0,
            'generations_completed': 0,
            'migrations_performed': 0,
            'crossovers_performed': 0,
            'mutations_performed': 0,
            'local_search_applications': 0,
            'local_search_improvements': 0,
            'elite_mutations': 0,
            'repairs_performed': 0
        }
        self.knapsack = knapsack_instance
        self.n_items = knapsack_instance.n
        
        # 种群参数
        self.main_pop_size = main_pop_size
        self.sub_pop_num = sub_pop_num
        self.sub_pop_size = sub_pop_size
        self.total_pop_size = main_pop_size + sub_pop_num * sub_pop_size
        
        # 遗传参数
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
        
        # 进化参数
        self.max_generations = max_generations
        self.elite_keep = elite_keep
        self.elite_mutation_rate = elite_mutation_rate
        self.convergence_threshold = convergence_threshold
        self.tournament_size = tournament_size
        self.use_roulette = use_roulette
        
        # 局部搜索参数
        self.apply_local_search = apply_local_search
        self.local_search_interval = local_search_interval
        self.local_search_intensity = local_search_intensity
        
        # 修复参数
        self.repair_solutions = repair_solutions
        self.repair_method = repair_method
        
        # 性能优化参数
        self.use_fast_fitness = use_fast_fitness
        self.cache_fitness = cache_fitness
        self.batch_calculate = batch_calculate
        
        # 存储结果
        self.best_solution = None
        self.best_value = 0.0
        self.best_fitness = 0.0
        self.best_weight = 0.0
        self.generation_best_values = []
        self.generation_avg_values = []
        self.generation_feasible_rates = []
        
        # 缓存
        self.fitness_cache = {}  # 个体哈希值 -> 适应度
        self.value_cache = {}    # 个体哈希值 -> 价值
        self.weight_cache = {}   # 个体哈希值 -> 重量
        self.probability_cache = {}  # (个体哈希, 代) -> 概率
        
        # 初始化主种群和子种群
        self.main_population = self._initialize_population(main_pop_size)
        self.sub_populations = [self._initialize_population(sub_pop_size) 
                               for _ in range(sub_pop_num)]
        
        
        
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
        
        # 理论最优值上界
        self.theoretical_best = self.knapsack.get_best_possible_value()
    
    def _get_individual_hash(self, individual: List[int]) -> int:
        """快速计算个体哈希值（用于缓存）"""
        # 使用简单的哈希
        h = 0
        for bit in individual:
            h = (h * 31 + bit) & 0xFFFFFFFF
        return h
    
    def _initialize_population(self, pop_size: int) -> List[List[int]]:
        """初始化种群 - 生成二进制编码的解"""
        population = []
        
        for _ in range(pop_size):
            # 随机生成初始解
            individual = [random.randint(0, 1) for _ in range(self.n_items)]
            
            # 修复不可行解
            if self.repair_solutions:
                if self.repair_method == 'greedy':
                    individual = self.knapsack.greedy_repair(individual)
                else:
                    individual = self.knapsack.repair_solution(individual)
                self.stats['repairs_performed'] += 1
            
            population.append(individual)
        
        return population
    
    def _calculate_value_fast(self, individual: List[int]) -> float:
        """快速计算解的价值（使用缓存）"""
        ind_hash = self._get_individual_hash(individual)
        
        if self.cache_fitness and ind_hash in self.value_cache:
            self.stats['cache_hits'] += 1
            return self.value_cache[ind_hash]
        
        value = self.knapsack.calculate_total_value(individual)
        self.stats['value_calculations'] += 1
        
        if self.cache_fitness:
            self.value_cache[ind_hash] = value
        
        return value
    
    def _calculate_weight_fast(self, individual: List[int]) -> float:
        """快速计算解的重量（使用缓存）"""
        ind_hash = self._get_individual_hash(individual)
        
        if self.cache_fitness and ind_hash in self.weight_cache:
            self.stats['cache_hits'] += 1
            return self.weight_cache[ind_hash]
        
        weight = self.knapsack.calculate_total_weight(individual)
        self.stats['weight_calculations'] += 1
        
        if self.cache_fitness:
            self.weight_cache[ind_hash] = weight
        
        return weight
    
    def _calculate_fitness_fast(self, individual: List[int]) -> float:
        """快速计算适应度（使用缓存）"""
        ind_hash = self._get_individual_hash(individual)
        
        if self.cache_fitness and ind_hash in self.fitness_cache:
            self.stats['cache_hits'] += 1
            return self.fitness_cache[ind_hash]
        
        fitness = self.knapsack.get_fitness(individual)
        self.stats['fitness_calculations'] += 1
        
        if self.cache_fitness:
            self.fitness_cache[ind_hash] = fitness
        
        return fitness
    
    def _batch_calculate_fitness(self, population: List[List[int]]) -> List[float]:
        """批量计算适应度"""
        if not self.batch_calculate:
            return [self._calculate_fitness_fast(ind) for ind in population]
        
        # 批量计算
        fitness_values = []
        for ind in population:
            fitness = self._calculate_fitness_fast(ind)
            fitness_values.append(fitness)
        
        return fitness_values
    
    def _precalculate_fitness_all(self):
        """预计算所有个体的适应度"""
        all_individuals = self.main_population.copy()
        for sub_pop in self.sub_populations:
            all_individuals.extend(sub_pop)
        
        self._batch_calculate_fitness(all_individuals)
    
    def _calculate_population_variance_fast(self, population: List[List[int]]) -> float:
        """快速计算种群适应度方差"""
        fitness_values = self._batch_calculate_fitness(population)
        
        if len(fitness_values) <= 1:
            return 0.0
        
        # 计算方差
        mean = np.mean(fitness_values)
        variance = np.var(fitness_values)
        
        return variance
    
    def _roulette_wheel_selection_fast(self, population: List[List[int]], 
                                      fitness_values: List[float], n_select: int) -> List[List[int]]:
        """快速轮盘赌选择"""
        if n_select == 0:
            return []
        
        # 处理负适应度
        min_fitness = min(fitness_values)
        if min_fitness <= 0:
            adjusted_fitness = [f - min_fitness + 1e-6 for f in fitness_values]
        else:
            adjusted_fitness = fitness_values
        
        total_fitness = sum(adjusted_fitness)
        if total_fitness == 0:
            return random.choices(population, k=n_select)
        
        # 使用numpy加速
        probabilities = np.array(adjusted_fitness) / total_fitness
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
    
    def _pmx_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """
        部分匹配交叉（PMX）的二进制版本
        对二进制编码进行部分匹配交叉
        """
        n = len(parent1)
        
        # 随机选择两个交叉点
        if n < 3:
            return parent1[:], parent2[:]
        
        point1 = random.randint(0, n-2)
        point2 = random.randint(point1+1, n-1)
        
        def pmx_for_binary(p1, p2):
            """对二进制编码执行PMX"""
            child = [-1] * n
            
            # 复制交叉段
            for i in range(point1, point2+1):
                child[i] = p1[i]
            
            # 处理冲突
            for i in range(point1, point2+1):
                if p2[i] not in child:
                    # 查找替代位置
                    j = i
                    while point1 <= j <= point2:
                        value = p2[j]
                        if value in child[point1:point2+1]:
                            j = p2.index(value)
                        else:
                            break
                    
                    if not (point1 <= j <= point2):
                        # 寻找空位放置
                        for k in range(n):
                            if child[k] == -1:
                                child[k] = p2[i]
                                break
            
            # 填充剩余位置
            for i in range(n):
                if child[i] == -1:
                    child[i] = p2[i]
            
            return child
        
        # 生成两个子代
        child1 = pmx_for_binary(parent1, parent2)
        child2 = pmx_for_binary(parent2, parent1)
        
        return child1, child2
    
    def _uniform_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """
        均匀交叉 - 更适合二进制编码
        每个基因以0.5的概率从父代继承
        """
        n = len(parent1)
        child1 = [0] * n
        child2 = [0] * n
        
        for i in range(n):
            if random.random() < 0.5:
                child1[i] = parent1[i]
                child2[i] = parent2[i]
            else:
                child1[i] = parent2[i]
                child2[i] = parent1[i]
        
        return child1, child2
    
    def _single_point_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """单点交叉"""
        n = len(parent1)
        if n < 2:
            return parent1[:], parent2[:]
        
        point = random.randint(1, n-1)
        
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        
        return child1, child2
    
    def _inversion_mutation_binary(self, individual: List[int]) -> List[int]:
        """
        二进制编码的倒位变异
        随机选择一个片段并反转其中的基因
        """
        n = len(individual)
        
        if n < 2:
            return individual[:]
        
        # 随机选择倒位区间
        start = random.randint(0, n-1)
        length = random.randint(2, min(10, n//2))
        end = (start + length) % n
        
        # 执行倒位
        mutated = individual.copy()
        
        if start <= end:
            # 简单反转
            mutated[start:end+1] = [1 - x for x in reversed(individual[start:end+1])]
        else:
            # 环形反转
            segment = individual[start:] + individual[:end+1]
            reversed_segment = [1 - x for x in reversed(segment)]
            mutated[start:] = reversed_segment[:n-start]
            mutated[:end+1] = reversed_segment[n-start:]
        
        return mutated
    
    def _bit_flip_mutation(self, individual: List[int]) -> List[int]:
        """位翻转变异"""
        n = len(individual)
        mutated = individual.copy()
        
        # 随机翻转一些位
        flip_prob = 1.0 / n  # 平均每个基因有1/n的概率翻转
        for i in range(n):
            if random.random() < flip_prob:
                mutated[i] = 1 - mutated[i]
        
        return mutated
    
    def _swap_mutation(self, individual: List[int]) -> List[int]:
        """交换变异：随机交换两个位置的基因"""
        n = len(individual)
        if n < 2:
            return individual[:]
        
        mutated = individual.copy()
        i, j = random.sample(range(n), 2)
        mutated[i], mutated[j] = mutated[j], mutated[i]
        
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
    
    def _local_search_bit_flip(self, solution: List[int], max_iterations: int = 10) -> List[int]:
        """
        局部搜索：位翻转优化
        尝试翻转每个位，保留改进
        """
        n = len(solution)
        best_solution = solution.copy()
        best_value = self._calculate_fitness_fast(best_solution)
        improved = True
        iteration = 0
        
        while improved and iteration < max_iterations:
            improved = False
            iteration += 1
            
            for i in range(n):
                # 尝试翻转第i位
                new_solution = best_solution.copy()
                new_solution[i] = 1 - new_solution[i]
                
                # 修复不可行解
                if self.repair_solutions:
                    if self.repair_method == 'greedy':
                        new_solution = self.knapsack.greedy_repair(new_solution)
                    else:
                        new_solution = self.knapsack.repair_solution(new_solution)
                
                new_value = self._calculate_fitness_fast(new_solution)
                
                if new_value > best_value + 1e-6:
                    best_solution = new_solution
                    best_value = new_value
                    improved = True
                    self.stats['local_search_improvements'] += 1
                    break  # 找到改进就重新开始
            
            if not improved:
                # 尝试交换两个位置
                for i in range(n):
                    for j in range(i+1, n):
                        if best_solution[i] != best_solution[j]:
                            new_solution = best_solution.copy()
                            new_solution[i], new_solution[j] = new_solution[j], new_solution[i]
                            
                            # 修复不可行解
                            if self.repair_solutions:
                                if self.repair_method == 'greedy':
                                    new_solution = self.knapsack.greedy_repair(new_solution)
                                else:
                                    new_solution = self.knapsack.repair_solution(new_solution)
                            
                            new_value = self._calculate_fitness_fast(new_solution)
                            
                            if new_value > best_value + 1e-6:
                                best_solution = new_solution
                                best_value = new_value
                                improved = True
                                self.stats['local_search_improvements'] += 1
                                break
                    
                    if improved:
                        break
        
        return best_solution
    
    def _apply_elite_local_search(self, population: List[List[int]], 
                                fitness_values: List[float], generation: int) -> List[List[int]]:
        """
        对精英个体应用局部搜索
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
            original_value = self._calculate_value_fast(population[idx])
            
            # 应用局部搜索
            optimized_solution = self._local_search_bit_flip(population[idx], 5)
            optimized_value = self._calculate_value_fast(optimized_solution)
            
            if optimized_value > original_value + 1e-6:
                new_population[idx] = optimized_solution
                self.stats['local_search_applications'] += 1
        
        return new_population
    
    def _elite_mutation(self, elites: List[List[int]]) -> List[List[int]]:
        """
        对精英个体进行轻度变异
        """
        mutated_elites = []
        
        for elite in elites:
            if random.random() < self.elite_mutation_rate:
                # 轻度变异：随机翻转1-2个位
                n = len(elite)
                mutated = elite.copy()
                num_mutations = random.randint(1, 2)
                
                for _ in range(num_mutations):
                    idx = random.randint(0, n-1)
                    mutated[idx] = 1 - mutated[idx]
                
                # 修复不可行解
                if self.repair_solutions:
                    if self.repair_method == 'greedy':
                        mutated = self.knapsack.greedy_repair(mutated)
                    else:
                        mutated = self.knapsack.repair_solution(mutated)
                
                mutated_elites.append(mutated)
                self.stats['elite_mutations'] += 1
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
            
            # 用主种群精英替换
            if main_elites:
                elite_idx = i % len(main_elites)
                sub_pop[sub_worst_idx] = main_elites[elite_idx][:]
        
        # 子 -> 主迁移
        if all_sub_elites:
            main_worst_idx = np.argmin(main_fitness)
            selected_elite = random.choice(all_sub_elites)
            self.main_population[main_worst_idx] = selected_elite[:]
    
    def _evolve_population_fast(self, population: List[List[int]], 
                              variance: float, generation: int, pop_type: str = 'main') -> List[List[int]]:
        """快速进化一个种群"""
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
                    # 随机选择交叉算子
                    crossover_type = random.choice(['uniform', 'single_point', 'pmx'])
                    if crossover_type == 'uniform':
                        child1, child2 = self._uniform_crossover(parent1, parent2)
                    elif crossover_type == 'single_point':
                        child1, child2 = self._single_point_crossover(parent1, parent2)
                    else:
                        child1, child2 = self._pmx_crossover(parent1, parent2)
                else:
                    child1, child2 = parent1[:], parent2[:]
                
                new_population.extend([child1, child2])
            else:
                new_population.append(parents[i][:])
        
        # 批量变异
        for i in range(len(new_population)):
            # 计算自适应变异概率
            pm = self._adaptive_probability_fast(new_population[i], population, fitness_values, variance, generation, False)
            
            if random.random() < pm:
                # 随机选择变异算子
                mutation_type = random.choice(['inversion', 'bit_flip', 'swap'])
                if mutation_type == 'inversion':
                    new_population[i] = self._inversion_mutation_binary(new_population[i])
                elif mutation_type == 'bit_flip':
                    new_population[i] = self._bit_flip_mutation(new_population[i])
                else:
                    new_population[i] = self._swap_mutation(new_population[i])
        
        # 修复不可行解
        if self.repair_solutions:
            for i in range(len(new_population)):
                if not self.knapsack.is_feasible(new_population[i]):
                    if self.repair_method == 'greedy':
                        new_population[i] = self.knapsack.greedy_repair(new_population[i])
                    else:
                        new_population[i] = self.knapsack.repair_solution(new_population[i])
                    self.stats['repairs_performed'] += 1
        
        # 对种群应用局部搜索
        new_population = self._apply_elite_local_search(new_population, fitness_values, generation)
        
        # 保留精英（替换最差的个体）
        for i, elite in enumerate(elites):
            replace_idx = -1 - i
            if abs(replace_idx) <= len(new_population):
                new_population[replace_idx] = elite[:]
        
        return new_population
    
    def _post_optimization(self, solution: List[int]) -> List[int]:
        """
        后处理优化：对最终解进行深度优化
        """
        if not self.apply_local_search:
            return solution
        
        print("开始后处理优化...")
        original_value = self._calculate_value_fast(solution)
        
        # 深度局部搜索优化
        optimized = self._local_search_bit_flip(solution, max_iterations=20)
        optimized_value = self._calculate_value_fast(optimized)
        
        improvement = optimized_value - original_value
        if improvement > 1e-6:
            print(f"后处理优化改进: {improvement:.2f} ({original_value:.2f} -> {optimized_value:.2f})")
        else:
            print("后处理优化无显著改进")
        
        return optimized
    
    def run(self, verbose: bool = True, plot_progress: bool = True):
        """运行优化版算法"""
        start_time = time.time()
        no_improve_count = 0
        
        if verbose:
            print("=" * 60)
            print("优化版协同-自适应混合遗传算法（用于0-1背包问题）")
            print(f"物品数量: {self.n_items}")
            print(f"背包容量: {self.knapsack.capacity:.2f}")
            print(f"理论最优上界: {self.theoretical_best:.2f}")
            print(f"主种群: {self.main_pop_size}，子种群: {self.sub_pop_num}×{self.sub_pop_size}")
            print(f"最大代数: {self.max_generations}")
            print(f"局部搜索: {'开启' if self.apply_local_search else '关闭'}")
            print(f"修复方法: {self.repair_method}")
            print(f"变异概率范围: [{self.pm_min:.3f}, {self.pm_max:.3f}]")
            print("=" * 60)
        
        for gen in range(self.max_generations):
            self.stats['generations_completed'] += 1
            
            # 1. 评估所有种群并更新全局最优
            all_individuals = self.main_population.copy()
            for sub_pop in self.sub_populations:
                all_individuals.extend(sub_pop)
            
            # 批量计算适应度和价值
            fitness_values = self._batch_calculate_fitness(all_individuals)
            best_idx = np.argmax(fitness_values)
            current_best = all_individuals[best_idx]
            current_value = self._calculate_value_fast(current_best)
            current_weight = self._calculate_weight_fast(current_best)
            
            # 计算可行解比例
            feasible_count = sum(1 for ind in all_individuals if self.knapsack.is_feasible(ind))
            feasible_rate = feasible_count / len(all_individuals)
            self.generation_feasible_rates.append(feasible_rate)
            
            # 更新全局最优
            if current_value > self.best_value and self.knapsack.is_feasible(current_best):
                self.best_value = current_value
                self.best_solution = current_best[:]
                self.best_weight = current_weight
                self.best_fitness = fitness_values[best_idx]
                no_improve_count = 0
                
                if verbose and no_improve_count == 0:
                    print(f"★ 代数 {gen:4d}: 发现新最优 价值={current_value:.2f}, 重量={current_weight:.2f}")
            else:
                no_improve_count += 1
            
            # 记录统计信息
            values = [self._calculate_value_fast(ind) for ind in all_individuals]
            avg_value = np.mean(values)
            self.generation_best_values.append(self.best_value)
            self.generation_avg_values.append(avg_value)
            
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
                if len(self.generation_best_values) > 0:
                    cache_hit_rate = self.stats['cache_hits'] / max(1, self.stats['cache_hits'] + self.stats['fitness_calculations'])
                    feasible_rate_percent = feasible_rate * 100
                    gap_to_optimal = ((self.theoretical_best - self.best_value) / self.theoretical_best * 100) if self.theoretical_best > 0 else 0
                    
                    print(f"代 {gen:4d}: 最优={self.best_value:.2f}, 当前={current_value:.2f}, "
                          f"平均={avg_value:.2f}, 可行率={feasible_rate_percent:.1f}%, "
                          f"与上界差距={gap_to_optimal:.2f}%")
            
            # 收敛检查
            if no_improve_count >= self.convergence_threshold:
                if verbose:
                    print(f"\n连续 {self.convergence_threshold} 代无改进，提前终止")
                break
        
        # 后处理优化
        if self.apply_local_search and self.best_solution is not None:
            print("\n" + "="*40)
            print("开始最终后处理优化...")
            print("="*40)
            
            original_best = self.best_value
            self.best_solution = self._post_optimization(self.best_solution)
            self.best_value = self._calculate_value_fast(self.best_solution)
            self.best_weight = self._calculate_weight_fast(self.best_solution)
            
            if self.best_value > original_best + 1e-6:
                print(f"后处理优化改进: {original_best:.2f} -> {self.best_value:.2f}")
        
        end_time = time.time()
        total_time = end_time - start_time
        
        if verbose:
            print("\n" + "=" * 60)
            print("算法运行完成")
            print(f"总运行时间: {total_time:.2f} 秒")
            print(f"最终最优价值: {self.best_value:.2f}")
            print(f"最终最优重量: {self.best_weight:.2f}")
            print(f"背包容量: {self.knapsack.capacity:.2f}")
            print(f"是否可行: {'是' if self.knapsack.is_feasible(self.best_solution) else '否'}")
            print(f"与理论最优上界差距: {self.theoretical_best - self.best_value:.2f}")
            print(f"相对差距: {(self.theoretical_best - self.best_value) / self.theoretical_best * 100:.2f}%")
            print(f"收敛代数: {len(self.generation_best_values)}")
            print(f"性能统计:")
            print(f"  适应度计算次数: {self.stats['fitness_calculations']}")
            print(f"  价值计算次数: {self.stats['value_calculations']}")
            print(f"  缓存命中次数: {self.stats['cache_hits']}")
            print(f"  缓存命中率: {self.stats['cache_hits']/max(1, self.stats['fitness_calculations']):.1%}")
            print(f"  局部搜索应用: {self.stats['local_search_applications']}")
            print(f"  局部搜索改进: {self.stats['local_search_improvements']}")
            print(f"  精英变异次数: {self.stats['elite_mutations']}")
            print(f"  修复操作次数: {self.stats['repairs_performed']}")
            print("=" * 60)
        
        # 绘制收敛曲线
        if plot_progress:
            self._plot_convergence()
            
        return self.best_solution, self.best_value
    
    def _plot_convergence(self):
        """绘制收敛曲线"""
        plt.figure(figsize=(12, 8))
        
        # 子图1: 价值收敛曲线
        plt.subplot(2, 2, 1)
        generations = list(range(len(self.generation_best_values)))
        plt.plot(generations, self.generation_best_values, 'b-', linewidth=2, label='最优价值')
        plt.plot(generations, self.generation_avg_values, 'r--', linewidth=1, label='平均价值')
        if hasattr(self, 'theoretical_best'):
            plt.axhline(y=self.theoretical_best, color='g', linestyle=':', linewidth=2, label='理论上界')
        plt.xlabel('进化代数')
        plt.ylabel('背包价值')
        plt.title('算法收敛曲线')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 子图2: 种群方差曲线
        plt.subplot(2, 2, 2)
        plt.plot(generations, self.variance_history['main'], 'b-', linewidth=2, label='主种群方差')
        for i in range(self.sub_pop_num):
            if i < len(self.variance_history['sub']):
                plt.plot(generations, self.variance_history['sub'][i], '--', linewidth=1, 
                        label=f'子种群{i+1}方差', alpha=0.7)
        plt.xlabel('进化代数')
        plt.ylabel('适应度方差')
        plt.title('种群多样性变化')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 子图3: 可行解比例
        plt.subplot(2, 2, 3)
        if hasattr(self, 'generation_feasible_rates') and self.generation_feasible_rates:
            plt.plot(generations, self.generation_feasible_rates, 'g-', linewidth=2)
            plt.xlabel('进化代数')
            plt.ylabel('可行解比例')
            plt.title('可行解比例变化')
            plt.grid(True, alpha=0.3)
        
        # 子图4: 最优解物品分布
        plt.subplot(2, 2, 4)
        if self.best_solution is not None:
            selected_items = [i for i, val in enumerate(self.best_solution) if val == 1]
            not_selected_items = [i for i, val in enumerate(self.best_solution) if val == 0]
            
            plt.bar(range(len(selected_items)), 
                   [self.knapsack.values[i] for i in selected_items], 
                   color='green', alpha=0.7, label='选中物品价值')
            plt.bar(range(len(selected_items)), 
                   [self.knapsack.weights[i] for i in selected_items], 
                   color='blue', alpha=0.5, label='选中物品重量', bottom=0)
            
            plt.xlabel('选中物品索引')
            plt.ylabel('价值/重量')
            plt.title(f'最优解: {len(selected_items)}/{self.n_items}物品, 价值={self.best_value:.2f}')
            plt.legend()
            plt.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.show()


# ============================================================================
# 测试代码
# ============================================================================

def create_knapsack_instance(n_items: int = 20, capacity_ratio: float = 0.5, seed: int = 42) -> KnapsackInstance:
    """创建随机背包问题实例"""
    random.seed(seed)
    np.random.seed(seed)
    
    items = []
    total_weight = 0
    
    for i in range(n_items):
        weight = random.uniform(1, 50)
        value = random.uniform(10, 100) + weight * 0.5  # 价值与重量正相关
        items.append(KnapsackItem(i, weight, value))
        total_weight += weight
    
    capacity = total_weight * capacity_ratio
    
    return KnapsackInstance(items, capacity)

def load_knapsack_file(filepath: str) -> KnapsackInstance:
    """加载背包问题文件"""
    items = []
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # 解析文件格式
    n_items = 0
    capacity = 0
    
    for i, line in enumerate(lines):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        
        parts = line.split()
        
        if i == 0:
            # 第一行：物品数量
            n_items = int(parts[0])
        elif i == 1:
            # 第二行：背包容量
            capacity = float(parts[0])
        else:
            # 后续行：物品重量和价值
            if len(parts) >= 2:
                weight = float(parts[0])
                value = float(parts[1])
                items.append(KnapsackItem(len(items), weight, value))
    
    if len(items) != n_items:
        print(f"警告: 文件中的物品数量({n_items})与实际数量({len(items)})不匹配")
    
    return KnapsackInstance(items, capacity)

def test_standard_knapsack():
    """测试标准背包问题"""
    print("标准背包问题测试")
    print("="*60)
    
    # 创建测试实例
    n_items = 50
    capacity_ratio = 0.4
    
    knapsack_instance = create_knapsack_instance(n_items=n_items, capacity_ratio=capacity_ratio, seed=42)
    print(f"创建背包问题: {n_items} 个物品")
    print(f"背包容量: {knapsack_instance.capacity:.2f}")
    print(f"总物品重量: {sum(item.weight for item in knapsack_instance.items):.2f}")
    print(f"理论最优上界: {knapsack_instance.get_best_possible_value():.2f}")
    
    # 运行算法
    ga = OptimizedAdaptiveCooperativeGA_Knapsack(
        knapsack_instance=knapsack_instance,
        # 种群参数
        main_pop_size=100,
        sub_pop_num=4,
        sub_pop_size=30,
        # 遗传参数
        pc_max=0.85,
        pc_min=0.5,
        pm_max=0.12,
        pm_min=0.01,
        # 自适应参数
        lambda_0=3.0,
        alpha=0.5,
        beta=0.3,
        # 协同参数
        migration_interval=20,
        migration_num=3,
        # 进化参数
        max_generations=800,
        elite_keep=5,
        elite_mutation_rate=0.1,
        # 局部搜索参数
        apply_local_search=True,
        local_search_interval=15,
        local_search_intensity=4,
        # 修复参数
        repair_solutions=True,
        repair_method='greedy',
        # 终止条件
        convergence_threshold=60,
        tournament_size=4,
        use_roulette=True,
        # 性能参数
        use_fast_fitness=True,
        cache_fitness=True,
        batch_calculate=True
    )
    
    start_time = time.time()
    best_solution, best_value = ga.run(verbose=True, plot_progress=True)
    end_time = time.time()
    
    # 输出详细信息
    print("\n" + "="*60)
    print("最优解详细信息:")
    selected_items = [i for i, val in enumerate(best_solution) if val == 1]
    total_weight = sum(knapsack_instance.items[i].weight for i in selected_items)
    total_value = sum(knapsack_instance.items[i].value for i in selected_items)
    
    print(f"选中物品数量: {len(selected_items)}")
    print(f"总重量: {total_weight:.2f} / {knapsack_instance.capacity:.2f}")
    print(f"总价值: {total_value:.2f}")
    print(f"物品利用率: {len(selected_items)}/{n_items} ({len(selected_items)/n_items*100:.1f}%)")
    print(f"重量利用率: {total_weight/knapsack_instance.capacity*100:.1f}%")
    
    # 显示价值最高的几个物品
    print("\n价值最高的5个物品:")
    sorted_items = sorted(knapsack_instance.items, key=lambda x: x.value, reverse=True)
    for i, item in enumerate(sorted_items[:5]):
        status = "✓" if best_solution[item.id] == 1 else "✗"
        print(f"  物品{item.id:3d}: 价值={item.value:6.2f}, 重量={item.weight:6.2f}, "
              f"价值重量比={item.value_weight_ratio:6.2f} {status}")
    
    print(f"\n总耗时: {end_time - start_time:.2f} 秒")
    
    return best_value, total_weight

def test_large_knapsack():
    """测试大规模背包问题"""
    print("\n" + "="*60)
    print("大规模背包问题测试 (200个物品)")
    print("="*60)
    
    knapsack_instance = create_knapsack_instance(n_items=200, capacity_ratio=0.3, seed=123)
    
    ga = OptimizedAdaptiveCooperativeGA_Knapsack(
        knapsack_instance=knapsack_instance,
        main_pop_size=150,
        sub_pop_num=5,
        sub_pop_size=40,
        max_generations=1200,
        apply_local_search=True,
        repair_method='greedy'
    )
    
    best_solution, best_value = ga.run(verbose=True, plot_progress=True)
    
    selected_items = [i for i, val in enumerate(best_solution) if val == 1]
    total_weight = sum(knapsack_instance.items[i].weight for i in selected_items)
    
    print(f"\n最优解: 价值={best_value:.2f}, 重量={total_weight:.2f}/{knapsack_instance.capacity:.2f}")
    print(f"选中物品: {len(selected_items)}/{knapsack_instance.n}")

def main():
    """主测试函数"""
    print("优化版协同-自适应混合遗传算法 (0-1背包问题)")
    print("="*60)
    
    # 测试标准背包问题
    best_value, best_weight = test_standard_knapsack()
    
    # 测试大规模背包问题
    test_large_knapsack()
    
    # 测试已知数据集（如果存在）
    test_files = ["knapsack_10.txt", "knapsack_20.txt", "knapsack_50.txt"]
    
    for filename in test_files:
        try:
            print(f"\n测试文件: {filename}")
            knapsack_instance = load_knapsack_file(filename)
            print(f"加载成功: {knapsack_instance.n} 个物品, 容量={knapsack_instance.capacity}")
            
            # 根据物品数量调整参数
            n = knapsack_instance.n
            if n <= 20:
                main_size = 80
                sub_num = 3
                sub_size = 25
                max_gen = 500
            elif n <= 50:
                main_size = 100
                sub_num = 4
                sub_size = 30
                max_gen = 800
            else:
                main_size = 150
                sub_num = 5
                sub_size = 40
                max_gen = 1200
            
            # 运行优化算法
            start_time = time.time()
            
            ga = OptimizedAdaptiveCooperativeGA_Knapsack(
                knapsack_instance=knapsack_instance,
                main_pop_size=main_size,
                sub_pop_num=sub_num,
                sub_pop_size=sub_size,
                max_generations=max_gen,
                apply_local_search=True,
                repair_method='greedy'
            )
            
            best_solution, best_value = ga.run(verbose=True, plot_progress=True)
            
            end_time = time.time()
            print(f"总耗时: {end_time - start_time:.2f} 秒")
            
        except FileNotFoundError:
            print(f"未找到文件: {filename}")
            continue
        except Exception as e:
            print(f"加载文件 {filename} 时出错: {e}")
            continue

if __name__ == "__main__":
    main()