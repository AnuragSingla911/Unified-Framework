"""Bradley-Terry model with ties for pairwise ranking."""

import numpy as np
from typing import Any
from scipy.optimize import minimize
from collections import defaultdict

from llm_eval.schema import BradleyTerryRanking, PairwiseComparison


class BradleyTerryRanker:
    """Bradley-Terry model with ties for ranking from pairwise comparisons."""
    
    def __init__(self, tie_weight: float = 0.5, max_iterations: int = 100):
        """Initialize ranker.
        
        Args:
            tie_weight: Weight for tie outcomes (0.5 = half win for each)
            max_iterations: Maximum optimization iterations
        """
        self.tie_weight = tie_weight
        self.max_iterations = max_iterations
        self.model_skills: dict[str, float] = {}
    
    def fit(self, comparisons: list[PairwiseComparison]) -> None:
        """Fit Bradley-Terry model using maximum likelihood estimation.
        
        Args:
            comparisons: List of pairwise comparisons
        """
        # Extract unique models
        models = set()
        for comp in comparisons:
            models.add(comp.model_a)
            models.add(comp.model_b)
        
        model_list = sorted(list(models))
        model_to_idx = {m: i for i, m in enumerate(model_list)}
        n_models = len(model_list)
        
        # Build win/loss/tie matrices
        wins = defaultdict(lambda: defaultdict(int))
        losses = defaultdict(lambda: defaultdict(int))
        ties = defaultdict(lambda: defaultdict(int))
        
        for comp in comparisons:
            a_idx = model_to_idx[comp.model_a]
            b_idx = model_to_idx[comp.model_b]
            
            if comp.winner == "model_a":
                wins[a_idx][b_idx] += 1
                losses[b_idx][a_idx] += 1
            elif comp.winner == "model_b":
                wins[b_idx][a_idx] += 1
                losses[a_idx][b_idx] += 1
            else:  # tie
                ties[a_idx][b_idx] += 1
                ties[b_idx][a_idx] += 1
        
        # Optimize log-likelihood
        def neg_log_likelihood(skills: np.ndarray) -> float:
            """Negative log-likelihood for Bradley-Terry with ties."""
            log_lik = 0.0
            
            for i in range(n_models):
                for j in range(n_models):
                    if i == j:
                        continue
                    
                    # P(i beats j) = skill_i / (skill_i + skill_j)
                    denom = np.exp(skills[i]) + np.exp(skills[j])
                    
                    # Wins by i over j
                    if wins[i][j] > 0:
                        prob_i_wins = np.exp(skills[i]) / denom
                        log_lik += wins[i][j] * np.log(prob_i_wins + 1e-10)
                    
                    # Ties
                    if ties[i][j] > 0:
                        # Tie probability (simplified)
                        prob_tie = self.tie_weight
                        log_lik += ties[i][j] * np.log(prob_tie + 1e-10)
            
            return -log_lik
        
        # Initial guess: all skills = 0 (log space)
        initial_skills = np.zeros(n_models)
        
        # Optimize
        result = minimize(
            neg_log_likelihood,
            initial_skills,
            method='BFGS',
            options={'maxiter': self.max_iterations}
        )
        
        # Store skills
        for i, model_id in enumerate(model_list):
            self.model_skills[model_id] = float(np.exp(result.x[i]))
    
    def rank(self, comparisons: list[PairwiseComparison]) -> list[BradleyTerryRanking]:
        """Rank models based on fitted skills.
        
        Args:
            comparisons: Pairwise comparisons (used for win/loss/tie counts)
            
        Returns:
            List of BradleyTerryRanking objects sorted by rank
        """
        if not self.model_skills:
            raise ValueError("Must call fit() before rank()")
        
        # Count wins/losses/ties per model
        stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"wins": 0, "losses": 0, "ties": 0}
        )
        
        for comp in comparisons:
            if comp.winner == "model_a":
                stats[comp.model_a]["wins"] += 1
                stats[comp.model_b]["losses"] += 1
            elif comp.winner == "model_b":
                stats[comp.model_b]["wins"] += 1
                stats[comp.model_a]["losses"] += 1
            else:
                stats[comp.model_a]["ties"] += 1
                stats[comp.model_b]["ties"] += 1
        
        # Sort by skill
        ranked = sorted(
            self.model_skills.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Build ranking objects
        results = []
        for rank, (model_id, skill) in enumerate(ranked, 1):
            model_stats = stats[model_id]
            results.append(BradleyTerryRanking(
                model_id=model_id,
                skill_estimate=skill,
                rank=rank,
                wins=model_stats["wins"],
                losses=model_stats["losses"],
                ties=model_stats["ties"]
            ))
        
        return results
    
    def get_win_probability(self, model_a: str, model_b: str) -> float:
        """Calculate probability that model_a beats model_b.
        
        Args:
            model_a: First model ID
            model_b: Second model ID
            
        Returns:
            Probability of model_a winning
        """
        if model_a not in self.model_skills or model_b not in self.model_skills:
            return 0.5
        
        skill_a = self.model_skills[model_a]
        skill_b = self.model_skills[model_b]
        
        return skill_a / (skill_a + skill_b)

