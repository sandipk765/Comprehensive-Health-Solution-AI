"""
NUTRITION AGENT — Personalised Diet + Workout Planner
=======================================================
Uses the RecommendationEngine to provide:
  - Disease-specific diet plans
  - Workout / exercise recommendations
  - BMI-aware adjustments
  - Ayurvedic yoga recommendations
"""

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


class NutritionAgent:

    # BMI thresholds
    UNDERWEIGHT = 18.5
    OVERWEIGHT  = 25.0
    OBESE       = 30.0

    def __init__(self, recommender=None):
        self.recommender = recommender

    def _bmi_category(self, bmi: float) -> str:
        if bmi < self.UNDERWEIGHT: return "underweight"
        if bmi < self.OVERWEIGHT:  return "normal"
        if bmi < self.OBESE:       return "overweight"
        return "obese"

    def get_plan(self, disease: str,
                 bmi: float = None,
                 age: int = None,
                 activity_level: str = None) -> dict:
        """
        Returns a full nutrition + workout plan.
        Adjusts recommendations based on BMI, age and activity.
        """
        base = {"diet": [], "workout": [], "yoga": [], "notes": [], "bmi_advice": []}

        if self.recommender:
            rec = self.recommender.get_recommendations(disease)
            base["diet"]    = rec.get("diet", [])
            base["workout"] = rec.get("workout", [])
            base["yoga"]    = rec["ayurvedic"].get("yoga", [])

        # BMI-based personalisation
        if bmi:
            cat = self._bmi_category(bmi)
            if cat == "obese":
                base["bmi_advice"] = [
                    "🔴 BMI indicates obesity — reduce caloric intake significantly",
                    "Prioritise low-calorie, high-fibre foods (vegetables, legumes)",
                    "45–60 mins cardio daily (walking, cycling, swimming)",
                    "Avoid sugar, refined carbs, fried foods completely"
                ]
            elif cat == "overweight":
                base["bmi_advice"] = [
                    "🟡 BMI slightly elevated — moderate calorie reduction advised",
                    "Increase vegetables and lean protein",
                    "30–45 mins brisk walking or cycling daily"
                ]
            elif cat == "underweight":
                base["bmi_advice"] = [
                    "🔵 BMI low — increase caloric intake with nutrient-dense foods",
                    "Include nuts, dairy, whole grains, eggs, legumes",
                    "Resistance/strength training to build muscle mass",
                    "Eat 5–6 small meals instead of 3 large ones"
                ]
            else:
                base["bmi_advice"] = [
                    "🟢 BMI is in normal range — maintain current diet",
                    "Continue regular physical activity"
                ]

        # Age-based adjustment
        if age:
            if age >= 60:
                base["notes"].append(
                    "Senior advisory: focus on calcium, vitamin D, easy-to-digest foods. "
                    "Avoid high-impact exercise — prefer walking, yoga, swimming."
                )
            elif age < 18:
                base["notes"].append(
                    "Adolescent: ensure adequate protein, iron, calcium for growth. "
                    "Avoid extreme diets."
                )

        return base

    def get_water_intake(self, weight_kg: float = 70, activity: str = "moderate") -> str:
        """Calculate recommended daily water intake."""
        base_ml = weight_kg * 35
        if activity == "high":
            base_ml += 500
        return f"{base_ml / 1000:.1f} litres per day"

    def get_calorie_target(self, weight_kg: float = 70,
                           height_cm: float = 170,
                           age: int = 30,
                           gender: str = "Male",
                           activity: str = "moderate") -> int:
        """Harris-Benedict BMR + activity factor."""
        if gender == "Male":
            bmr = 88.36 + (13.4 * weight_kg) + (4.8 * height_cm) - (5.7 * age)
        else:
            bmr = 447.6 + (9.25 * weight_kg) + (3.1 * height_cm) - (4.3 * age)

        factors = {"sedentary": 1.2, "light": 1.375, "moderate": 1.55, "active": 1.725, "high": 1.9}
        return int(bmr * factors.get(activity, 1.55))