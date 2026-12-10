# NutriBayes AI — Hybrid Food Recommendation System

An AI-based mini project that learns from your **updated health status** and helps fulfill your **daily protein and micronutrient goals** using **Rule-Based Reasoning** and **Bayes' Theorem**.

## Architecture

1. **Knowledge Base (`data/foods.json`)**
   - 42 curated foods with calories, protein, carbs, fat, fiber, sugar, iron, calcium, vitamin C, vitamin D, sodium, potassium, glycemic index (`low`/`medium`/`high`), meal slots, dietary tags, and allergens.

2. **Rule-Based Reasoning Engine (`engine/rule_engine.py`)**
   - **Target Derivation Rules**: Computes BMR (Mifflin-St Jeor), TDEE, daily protein goal (`g/kg` scaled by fitness goal, muscle soreness, and kidney safety cap), and clinical micronutrient targets.
   - **Hard Safety & Diet Filters**: Excludes foods violating diet preference (`vegan`, `vegetarian`, `pescatarian`), allergies, high-GI/sugar limits for `diabetes`, and high-sodium limits for `hypertension`.
   - **Nutrient Synergy & Symptom Rules**: Boosts Iron + Vitamin C pairs for anemia/fatigue, Calcium + Vitamin D for bone health, probiotic/easy-digest meals for bloating, and high protein-density foods when daily protein deficit is high.

3. **Bayes' Theorem Inference Engine (`engine/bayes_engine.py`)**
   - **Nutritional Need Posterior**:
     $$P(\text{Need} \mid E) = \frac{P(E \mid \text{Need}) \cdot P(\text{Need})}{P(E)}$$
     Dynamically infers posterior probabilities for Protein Need, Iron + Vit-C Need, Bone Mineral Need, Gut Balance Need, and Hydration Need from your latest health check-in and remaining daily intake gaps.
   - **Food Suitability & Online Prior Learning**:
     Maintains a Beta-Bernoulli prior $P(H_f) = \frac{\alpha_f}{\alpha_f + \beta_f}$ per food (updated whenever you Like, Skip, or Log meals) and combines it with conditional likelihoods for protein gap closure, micronutrient synergy, health-rule compatibility, and calorie budget fit.

4. **State Persistence & Web Dashboard (`engine/storage.py`, `app.py`, `static/`)**
   - SQLite database (`data/nutrition_ai.db`) stores health status history, daily meal logs, and Bayesian food priors.
   - Interactive dashboard with live health status updates, quick scenario presets, Bayes' Theorem math breakdown, fired-rules audit log, and a daily goal completion meal planner.

## How to Run

```powershell
python app.py
```

Then open **http://127.0.0.1:8000** in your browser.

## Run Tests

```powershell
python -m unittest discover -s tests -v
```
