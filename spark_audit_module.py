def audit_render_metrics(render_noise_value):
    """
    Simulates a PySpark ETL audit function.
    Flags if the render noise is above a certain threshold.
    """
    if render_noise_value > 0.5:
        return "HIGH_NOISE_WARNING"
    return "NORMAL"
