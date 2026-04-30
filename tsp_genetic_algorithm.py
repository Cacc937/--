import numpy as np
import random
import math
import os
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
from datetime import datetime

# 常量定义
PI = 3.141592
RRR = 6378.388  # 地球半径，用于GEO距离计算

class TSPProblem:
    """TSP问题类，用于读取和处理TSPLIB文件"""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.name = os.path.basename(filepath)
        self.dimension = 0
        self.edge_weight_type = "EUC_2D"  # 默认
        self.node_coords = {}  # 字典保存节点坐标
        self.distance_matrix = None
        
        self._read_tsp_file()
        self._calculate_distance_matrix()
    
    def _read_tsp_file(self):
        """读取TSPLIB格式的文件"""
        with open(self.filepath, 'r') as f:
            lines = f.readlines()
        
        reading_coords = False
        
        for line in lines:
            line = line.strip()
            
            if line.startswith("NAME"):
                self.name = line.split(":")[1].strip()
            elif line.startswith("DIMENSION"):
                self.dimension = int(line.split(":")[1].strip())
            elif line.startswith("EDGE_WEIGHT_TYPE"):
                self.edge_weight_type = line.split(":")[1].strip()
            elif line.startswith("NODE_COORD_SECTION"):
                reading_coords = True
                continue
            elif line.startswith("EOF") or line == "":
                break
            elif reading_coords:
                parts = line.split()
                if len(parts) >= 3:
                    node_id = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    self.node_coords[node_id] = (x, y)
    
    def _calculate_distance_matrix(self):
        """计算距离矩阵，根据EDGE_WEIGHT_TYPE选择计算方法"""
        n = self.dimension
        self.distance_matrix = np.zeros((n + 1, n + 1))  # 索引从1开始
        
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                if i == j:
                    self.distance_matrix[i][j] = 0
                else:
                    coord_i = self.node_coords[i]
                    coord_j = self.node_coords[j]
                    
                    if self.edge_weight_type == "EUC_2D":
                        # 欧几里得距离，四舍五入到最近整数
                        dist = math.sqrt((coord_i[0] - coord_j[0])**2 + (coord_i[1] - coord_j[1])**2)
                        self.distance_matrix[i][j] = round(dist)
                    elif self.edge_weight_type == "GEO":
                        # 地理距离计算，严格按TSPLIB官方说明
                        # 转换坐标为弧度
                        deg_i_x, min_i_x = int(coord_i[0]), coord_i[0] - int(coord_i[0])
                        deg_i_y, min_i_y = int(coord_i[1]), coord_i[1] - int(coord_i[1])
                        rad_i_x = PI * (deg_i_x + 5.0 * min_i_x / 3.0) / 180.0
                        rad_i_y = PI * (deg_i_y + 5.0 * min_i_y / 3.0) / 180.0
                        
                        deg_j_x, min_j_x = int(coord_j[0]), coord_j[0] - int(coord_j[0])
                        deg_j_y, min_j_y = int(coord_j[1]), coord_j[1] - int(coord_j[1])
                        rad_j_x = PI * (deg_j_x + 5.0 * min_j_x / 3.0) / 180.0
                        rad_j_y = PI * (deg_j_y + 5.0 * min_j_y / 3.0) / 180.0
                        
                        # 计算地理距离
                        q1 = math.cos(rad_i_x - rad_j_x)
                        q2 = math.cos(rad_i_y - rad_j_y)
                        q3 = math.cos(rad_i_y + rad_j_y)
                        dij = RRR * math.acos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0
                        self.distance_matrix[i][j] = int(dij)
                    else:
                        raise ValueError(f"Unsupported edge weight type: {self.edge_weight_type}")
    
    def get_distance(self, city1: int, city2: int) -> float:
        """获取两个城市之间的距离"""
        return self.distance_matrix[city1][city2]
    
    def get_all_cities(self) -> List[int]:
        """获取所有城市ID（从1到dimension）"""
        return list(range(1, self.dimension + 1))


class GeneticAlgorithmTSP:
    """遗传算法解决TSP问题"""
    
    def __init__(self, problem: TSPProblem, population_size: int = 100,
                 mutation_rate: float = 0.02,  # 降低默认变异率，避免破坏好解
                 crossover_rate: float = 0.85,
                 elite_size: int = 10, 
                 generations: int = 500,
                 tournament_size: int = 5):
        self.problem = problem
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.generations = generations
        self.tournament_size = tournament_size
        
        self.population = []
        self.best_fitness_history = []
        self.avg_fitness_history = []
        
        # 初始化种群
        self._initialize_population()
    
    def _initialize_population(self):
        """初始化种群，生成随机路径"""
        cities = self.problem.get_all_cities()
        for _ in range(self.population_size):
            individual = cities.copy()
            random.shuffle(individual)
            self.population.append(individual)
    
    def _calculate_fitness(self, individual: List[int]) -> float:
        """计算个体的适应度（路径总长度）"""
        total_distance = 0
        for i in range(len(individual)):
            city1 = individual[i]
            city2 = individual[(i + 1) % len(indivil)] dua # 回到起点
            total_distance += self.problem.get_distance(city1, city2)
        return total_distance
    
    def _tournament_selection(self) -> List[int]:
        """锦标赛选择"""
        tournament = random.sample(self.population, self.tournament_size)
        tournament_fitness = [(ind, self._calculate_fitness(ind)) for ind in tournament]
        # 选择适应度最小的（路径最短）
        tournament_fitness.sort(key=lambda x: x[1])
        return tournament_fitness[0][0].copy()
    
    def _ordered_crossover(self, parent1: List[int], parent2: List[int]) -> List[int]:
        """有序交叉（OX）"""
        size = len(parent1)
        child = [-1] * size
        
        # 随机选择两个切点
        start, end = sorted(random.sample(range(size), 2))
        
        # 复制父代1的切点之间的片段
        child[start:end+1] = parent1[start:end+1]
        
        # 填充剩余位置，保持顺序来自父代2
        current_pos = (end + 1) % size
        for city in parent2:
            if city not in child:
                child[current_pos] = city
                current_pos = (current_pos + 1) % size
        
        return child
    
    def _swap_mutation(self, individual: List[int]) -> List[int]:
        """交换变异"""
        if random.random() < self.mutation_rate:
            idx1, idx2 = random.sample(range(len(individual)), 2)
            individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
        return individual
    
    def _reverse_mutation(self, individual: List[int]) -> List[int]:
        """反转变异（更常用）"""
        if random.random() < self.mutation_rate:
            idx1, idx2 = sorted(random.sample(range(len(individual)), 2))
            individual[idx1:idx2+1] = reversed(individual[idx1:idx2+1])
        return individual
    
    def _mutate(self, individual: List[int]) -> List[int]:
        """变异操作，可以选择不同的变异方式"""
        # 这里使用反转变异，效果通常更好
        return self._reverse_mutation(individual)
    
    def _create_new_generation(self):
        """创建新一代种群"""
        new_population = []
        
        # 保留精英个体
        fitness_scores = [(ind, self._calculate_fitness(ind)) for ind in self.population]
        fitness_scores.sort(key=lambda x: x[1])
        elites = [ind.copy() for ind, fit in fitness_scores[:self.elite_size]]
        new_population.extend(elites)
        
        # 生成剩余个体
        while len(new_population) < self.population_size:
            parent1 = self._tournament_selection()
            parent2 = self._tournament_selection()
            
            # 交叉
            if random.random() < self.crossover_rate:
                child = self._ordered_crossover(parent1, parent2)
            else:
                child = parent1.copy() if random.random() < 0.5 else parent2.copy()
            
            # 变异
            child = self._mutate(child)
            new_population.append(child)
        
        self.population = new_population
    
    def run(self, verbose: bool = True) -> Tuple[List[int], float]:
        """运行遗传算法"""
        best_individual = None
        best_fitness = float('inf')
        
        for generation in range(self.generations):
            self._create_new_generation()
            
            # 评估当前种群
            fitness_scores = [(ind, self._calculate_fitness(ind)) for ind in self.population]
            fitness_scores.sort(key=lambda x: x[1])
            
            current_best_fitness = fitness_scores[0][1]
            current_best_individual = fitness_scores[0][0]
            
            # 更新全局最优
            if current_best_fitness < best_fitness:
                best_fitness = current_best_fitness
                best_individual = current_best_individual.copy()
                
                # 每50代打印一次进度
                if verbose and generation % 50 == 0:
                    print(f"Generation {generation}: Best Distance = {best_fitness}")
            
            # 记录历史数据
            self.best_fitness_history.append(best_fitness)
            avg_fitness = sum(fit for _, fit in fitness_scores) / len(fitness_scores)
            self.avg_fitness_history.append(avg_fitness)
        
        if verbose:
            print(f"Final Best Distance: {best_fitness}")
            print(f"Best Path: {best_individual}")
        
        return best_individual, best_fitness
    
    def plot_convergence(self):
        """绘制收敛曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.best_fitness_history, label='Best Fitness')
        plt.plot(self.avg_fitness_history, label='Average Fitness')
        plt.xlabel('Generation')
        plt.ylabel('Distance')
        plt.title(f'TSP Convergence - {self.problem.name}')
        plt.legend()
        plt.grid(True)
        plt.show()


def main():
    """主函数，测试代码"""
    # 设置文件路径（请根据实际情况修改）
    tsp_files = [
        "berlin52.tsp",  # berlin52.tsp
        "eil51.tsp",     # eil51.tsp
        "kroA100.tsp",   # kroA100.tsp
    ]
    
    for file in tsp_files:
        if os.path.exists(file):
            print(f"
Processing {file}...")
            
            # 创建TSP问题实例
            problem = TSPProblem(file)
            print(f"Problem: {problem.name}, Dimension: {problem.dimension}, Type: {problem.edge_weight_type}")
            
            # 创建遗传算法实例
            ga = GeneticAlgorithmTSP(
                problem=problem,
                population_size=100,
                mutation_rate=0.02,  # 较低变异率，避免破坏好解
                crossover_rate=0.85,
                elite_size=10,
                generations=500,
                tournament_size=5
            )
            
            # 运行遗传算法
            best_path, best_distance = ga.run(verbose=True)
            
            # 绘制收敛曲线
            ga.plot_convergence()
            
            # 绘制最优路径
            plot_best_path(problem, best_path, best_distance)
        else:
            print(f"File {file} not found!")


def plot_best_path(problem: TSPProblem, path: List[int], distance: float):
    """绘制最优路径"""
    coords = []
    for city in path:
        coords.append(problem.node_coords[city])
    coords.append(problem.node_coords[path[0]])  # 回到起点
    
    coords = np.array(coords)
    
    plt.figure(figsize=(10, 8))
    plt.plot(coords[:, 0], coords[:, 1], 'o-', markersize=8, linewidth=2)
    plt.scatter(coords[0, 0], coords[0, 1], color='red', s=100, label='Start/End', zorder=5)
    
    # 添加城市标签
    for i, city in enumerate(path):
        plt.annotate(str(city), (coords[i, 0], coords[i, 1]), fontsize=8, alpha=0.7)
    
    plt.title(f'Best Path for {problem.name} - Distance: {distance}')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()