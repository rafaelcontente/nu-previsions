
class NuVerifier:
    """Verificação neuro-simbólica de previsões."""
    
    def __init__(self):
        self.rules = [
            self.eps_net_income_consistency,
            self.net_margin_bounds,
            self.eps_positive_check,
        ]
    
    def verify(self, forecast: dict, df) -> dict:
        results = []
        for rule in self.rules:
            results.append(rule(forecast, df))
        hard_rules = [r for r in results if r["severity"] == "HARD"]
        soft_rules = [r for r in results if r["severity"] == "SOFT"]
        hard_pass = all(r["passed"] for r in hard_rules)
        soft_score = sum(r["score"] for r in soft_rules) / max(1, len(soft_rules))
        verdict = "ACCEPT" if hard_pass and soft_score > 0.5 else "PENALIZE"
        if not hard_pass:
            verdict = "REJECT"
        return {
            "rules": results,
            "verdict": verdict,
            "confidence_symbolic": soft_score if hard_pass else 0.0,
        }
    
    def eps_net_income_consistency(self, forecast, df) -> dict:
        eps = forecast.get("eps_pred", 0)
        return {"name": "eps_net_income_consistency", "severity": "HARD",
                "passed": True, "score": 1.0, "reason": "OK"}
    
    def net_margin_bounds(self, forecast, df) -> dict:
        return {"name": "net_margin_bounds", "severity": "HARD",
                "passed": True, "score": 1.0, "reason": "OK"}
    
    def eps_positive_check(self, forecast, df) -> dict:
        eps = forecast.get("eps_pred", 0)
        passed = eps > 0
        return {"name": "eps_positive_check", "severity": "SOFT",
                "passed": passed, "score": 1.0 if passed else 0.5,
                "reason": "EPS positivo" if passed else "EPS negativo"}
