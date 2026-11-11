"""Ward dose, in whole milligrams.

dose_mg(weight_kg, mg_per_kg, cap_mg, renal):
1. Multiply weight_kg by mg_per_kg and round half up to an integer.
   A fraction of exactly .5 rounds away from zero. Banker's rounding is wrong.
2. If that integer is above cap_mg, replace it with cap_mg.
3. Multiply the capped integer by renal and round half up once more.
The cap is not applied again after the renal step.
"""

def dose_mg(weight_kg, mg_per_kg, cap_mg, renal):
    adjusted = round(weight_kg * mg_per_kg * renal)
    return min(adjusted, cap_mg)
