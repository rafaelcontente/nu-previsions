
class NuReport:
    def to_dict(self, verified: dict, forecast: dict) -> dict:
        return {
            "eps_pred": forecast.get("eps_pred"),
            "mae": forecast.get("mae"),
            "p5": forecast.get("p5"),
            "p50": forecast.get("p50"),
            "p95": forecast.get("p95"),
            "coefficients": forecast.get("coefficients", {}),
            "verdict": verified.get("verdict"),
            "audit": verified.get("rules", []),
        }
