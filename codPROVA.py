import numpy as np
import random

# =============================================================================
# DEFINIÇÃO DO PROBLEMA (Exemplo Prático)
# =============================================================================
def function_sphere(x):
    """
    Função Objetivo (Benchmark clássico): Sphere Function.
    O objetivo é encontrar x tal que f(x) seja 0 (Mínimo Global).
    """
    return np.sum(x**2)

# =============================================================================
# CLASSE DO ALGORITMO ABC
# =============================================================================
class ArtificialBeeColony:
    def __init__(self, obj_func, n_pop, n_dim, min_bound, max_bound, limit, max_iter):
        self.obj_func = obj_func        # Função a ser otimizada
        self.n_pop = n_pop              # Tamanho da colônia (NP)
        self.n_employed = n_pop // 2    # Metade são empregadas
        self.n_onlooker = n_pop // 2    # Metade são observadoras
        self.n_dim = n_dim              # Dimensão do problema (variáveis)
        self.min_bound = min_bound      # Limite inferior
        self.max_bound = max_bound      # Limite superior
        self.limit = limit              # Critério para abandonar fonte (trial limit)
        self.max_iter = max_iter        # Critério de parada (iterações)

        # Estruturas de dados
        self.pop = np.zeros((self.n_employed, n_dim)) # Posições das fontes
        self.fitness = np.zeros(self.n_employed)      # Qualidade das fontes
        self.trials = np.zeros(self.n_employed)       # Contador de estagnação
        self.best_solution = None
        self.best_fitness = -np.inf

    def calculate_fitness(self, value):
        """Converte valor da função (minimização) em fitness (maximização)"""
        if value >= 0:
            return 1 / (1 + value)
        else:
            return 1 + abs(value)

    def initialize(self):
        """Inicialização aleatória da população"""
        for i in range(self.n_employed):
            self.pop[i] = self.min_bound + np.random.rand(self.n_dim) * (self.max_bound - self.min_bound)
            f_value = self.obj_func(self.pop[i])
            self.fitness[i] = self.calculate_fitness(f_value)

            # Guarda a melhor solução encontrada até agora
            if self.fitness[i] > self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_solution = self.pop[i].copy()

    # =========================================================================
    # FASE 1: ABELHAS EMPREGADAS (Exploração Local)
    # =========================================================================
    def employed_bees_phase(self):
        for i in range(self.n_employed):
            self._mutate_and_select(i)

    # =========================================================================
    # FASE 2: ABELHAS OBSERVADORAS (Seleção Probabilística)
    # =========================================================================
    def onlooker_bees_phase(self):
        # Cálculo das probabilidades (Roleta)
        # Quanto maior o fitness, maior a chance de ser escolhida
        total_fit = np.sum(self.fitness)
        probs = self.fitness / total_fit

        # Observadoras escolhem fontes baseadas na probabilidade
        t = 0 # contador de observadoras
        i = 0 # índice da fonte
        while t < self.n_onlooker:
            r = random.random()
            if r < probs[i]:
                # Se escolheu esta fonte, tenta melhorá-la
                self._mutate_and_select(i)
                t += 1
            i = (i + 1) % self.n_employed

    # =========================================================================
    # FASE 3: ABELHAS EXPLORADORAS (Reinicialização)
    # =========================================================================
    def scout_bees_phase(self):
        # Procura por fontes estagnadas (trials > limit)
        for i in range(self.n_employed):
            if self.trials[i] > self.limit:
                # Gera nova solução aleatória (reseta)
                self.pop[i] = self.min_bound + np.random.rand(self.n_dim) * (self.max_bound - self.min_bound)
                f_value = self.obj_func(self.pop[i])
                self.fitness[i] = self.calculate_fitness(f_value)
                self.trials[i] = 0 # Reseta contador

    def _mutate_and_select(self, i):
        """
        Método auxiliar: Perturbação e Seleção Gulosa.
        v_{ij} = x_{ij} + phi * (x_{ij} - x_{kj})
        """
        k = list(range(self.n_employed))
        k.remove(i)
        k = random.choice(k) # Vizinho aleatório diferente de i

        phi = np.random.uniform(-1, 1, self.n_dim) # Fator aleatório [-1, 1]

        # Gera nova solução candidata
        new_solution = self.pop[i] + phi * (self.pop[i] - self.pop[k])
        # Garante limites do mapa
        new_solution = np.clip(new_solution, self.min_bound, self.max_bound)

        # Avalia nova solução
        new_obj_val = self.obj_func(new_solution)
        new_fitness = self.calculate_fitness(new_obj_val)

        # Seleção Gulosa (Greedy Selection)
        if new_fitness > self.fitness[i]:
            self.pop[i] = new_solution
            self.fitness[i] = new_fitness
            self.trials[i] = 0 # Sucesso! Reseta contador de tentativas
        else:
            self.trials[i] += 1 # Falha! Incrementa contador

    # =========================================================================
    # EXECUÇÃO PRINCIPAL
    # =========================================================================
    def optimize(self):
        self.initialize()

        for it in range(self.max_iter):
            self.employed_bees_phase()
            self.onlooker_bees_phase()
            self.scout_bees_phase() # Memoriza a melhor solução global a cada iteração

            # Atualiza o melhor global
            best_idx = np.argmax(self.fitness)
            if self.fitness[best_idx] > self.best_fitness:
                self.best_fitness = self.fitness[best_idx]
                self.best_solution = self.pop[best_idx].copy()

            print(f"Iteração {it+1}: Melhor Valor = {1/self.best_fitness - 1:.6f}") # Reverte fitness p/ valor real

        return self.best_solution

# Parâmetros de Execução
if __name__ == "__main__":
    abc = ArtificialBeeColony(
        obj_func=function_sphere,
        n_pop=40,       # Tamanho da população
        n_dim=5,        # 5 variáveis (dimensões)
        min_bound=-100, # Espaço de busca [-100, 100]
        max_bound=100,
        limit=50,       # Limite para virar exploradora
        max_iter=100    # Total de iterações
    )

    melhor_solucao = abc.optimize()
    print("\nSolução Final Encontrada:", melhor_solucao)
    print("Valor da Função (Esperado ~0):", function_sphere(melhor_solucao))