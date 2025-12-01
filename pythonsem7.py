import pandas as pd
import spacy
import joblib
import re
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Model not found! Run: python -m spacy download en_core_web_sm")
    exit()

CSV_PATH = r"C:\Users\KIIT\Downloads\venv\Financial_data.csv"  # Update if needed

# Create models folder if not exists
if not os.path.exists("models"):
    os.makedirs("models")


# ------------------------------
# TRAIN THE MODEL
# ------------------------------
def train_model():
    print("[INFO] Starting training...")
    print(f"[INFO] Loading CSV from: {CSV_PATH}")

    if not os.path.exists(CSV_PATH):
        print(f"[ERROR] CSV file not found at: {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    print("[INFO] Columns in CSV:", list(df.columns))

    # Required columns
    expense_cols = [
        "Rent", "Loan_Repayment", "Insurance", "Groceries", "Transport",
        "Eating_Out", "Entertainment", "Utilities", "Healthcare",
        "Education", "Miscellaneous"
    ]

    required = ["Income", "Desired_Savings"] + expense_cols
    missing = [col for col in required if col not in df.columns]
    if missing:
        print(f"[ERROR] Missing columns: {missing}")
        return

    # Feature engineering
    df["Total_Expenses"] = df[expense_cols].sum(axis=1)
    X = df[["Income", "Total_Expenses"]]
    y = df["Desired_Savings"]

    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, "models/savings_model.pkl")
    print("\nMODEL TRAINED & SAVED SUCCESSFULLY!")
    print("Path: models/savings_model.pkl\n")
    print(f"Training R² score: {model.score(X_train, y_train):.4f}")
    print(f"Test R² score:     {model.score(X_test, y_test):.4f}\n")


# ------------------------------
# ROBUST NLP PARSER (Fixed & Improved)
# ------------------------------
def extract_numbers(text):
    """Extract all numbers (including 50k, 50,000, 50000.50, etc.)"""
    text = text.replace(",", "")
    # Matches: 50000, 50.5, 50k, 1.2lac, 1.5lakh (Indian style too)
    patterns = [
        r'\d+\.?\d*\s*[kK]',      # 50k, 1.5K
        r'\d+\.?\d*\s*[lL]ac',    # 1lac, 2.5lac
        r'\d+\.?\d*\s*[lL]akh',   # 1lakh, 1.2lakh
        r'\d{1,3}(?:,\d{3})*(?:\.\d+)?',  # Indian comma format
        r'\d+\.?\d*'              # Regular numbers
    ]
    nums = []
    for pattern in patterns:
        matches = re.findall(pattern, text)
        for m in matches:
            m = m.replace(",", "").lower()
            if m.endswith('k'):
                nums.append(float(m[:-1]) * 1000)
            elif m.endswith('lac') or m.endswith('lakh'):
                nums.append(float(m[:-3]) * 100000)
            else:
                nums.append(float(m))
    return nums


def parse_message(msg):
    text = msg.lower()
    income = None
    expenses = None

    # Extract all numbers first
    numbers = extract_numbers(msg)

    # Income keywords
    income_keywords = ["income", "salary", "earn", "earning", "earnning", "pay", "make", "get paid", "monthly income", "take home"]
    # Expense keywords
    expense_keywords = ["expense", "spend", "spent", "expenditure", "bill", "cost", "total spending", "monthly expense"]

    has_income = any(word in text for word in income_keywords)
    has_expense = any(word in text for word in expense_keywords)

    # Case 1: Both mentioned → take first two numbers
    if has_income and has_expense and len(numbers) >= 2:
        income = numbers[0]
        expenses = numbers[1]

    # Case 2: Only income mentioned
    elif has_income and numbers:
        income = numbers[0]

    # Case 3: Only expenses mentioned
    elif has_expense and numbers:
        expenses = numbers[0]

    # Fallback: Look for "income is 50000", "expenses 30000"
    if income is None:
        inc_match = re.search(r"income.*?(\d[\d,]*\.?\d*)", text)
        if not inc_match:
            inc_match = re.search(r"earn.*?(\d[\d,]*\.?\d*)", text)
        if not inc_match:
            inc_match = re.search(r"salary.*?(\d[\d,]*\.?\d*)", text)
        if inc_match:
            income = float(inc_match.group(1).replace(",", ""))

    if expenses is None:
        exp_match = re.search(r"expense.*?(\d[\d,]*\.?\d*)", text)
        if not exp_match:
            exp_match = re.search(r"spend.*?(\d[\d,]*\.?\d*)", text)
        if exp_match:
            expenses = float(exp_match.group(1).replace(",", ""))

    # Final fallback: if two numbers and "and" between → split
    if income is None and expenses is None and len(numbers) >= 2 and "and" in text:
        income = numbers[0]
        expenses = numbers[1]

    return income, expenses


# ------------------------------
# AI FINANCIAL ADVISOR
# ------------------------------
def advisor():
    print("\n" + "="*50)
    print("    AI FINANCIAL ADVISOR (Powered by ML + NLP)")
    print("="*50)
    print("Tell me your income and expenses naturally.")
    print("Examples:")
    print("   → my income is 80000 and expenses 50000")
    print("   → I earn 1 lakh but spend 60k")
    print("   → salary 75000, total spending 40,000")
    print("Type 'exit' or 'quit' to stop.\n")

    if not os.path.exists("models/savings_model.pkl"):
        print("[ERROR] Model not found!")
        print("First train the model by running:")
        print("    python ai_financial_advisor.py train")
        return

    model = joblib.load("models/savings_model.pkl")

    while True:
        try:
            msg = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if msg.lower() in ["exit", "quit", "bye", "stop"]:
            print("Stay financially smart! Goodbye!")
            break

        if not msg:
            continue

        income, expenses = parse_message(msg)

        if income is None or expenses is None:
            print("[Advisor] I couldn't catch both income and expenses.")
            print("    Try: 'income 60000 expenses 35000' or 'earn 80k spend 45k'")
            continue

        # Predict recommended savings
        try:
            predicted_savings = model.predict([[income, expenses]])[0]
        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")
            continue

        print(f"\n[AI Advisor] Analysis:")
        print(f"   • Monthly Income   : ₹{income:,.2f}")
        print(f"   • Total Expenses   : ₹{expenses:,.2f}")
        print(f"   • Recommended Savings : ₹{predicted_savings:,.2f}")

        if predicted_savings < 0:
            print("\n[Warning] You're spending more than you earn! Time to cut costs.")
        elif predicted_savings < 0.1 * income:
            print("\n[Tip] Try to save at least 20% of income for a secure future.")
        else:
            print("\n[Success] Great job! You're on track with healthy savings.")

        print("-" * 50)


# ------------------------------
# MAIN
# ------------------------------
import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].lower() == "train":
        train_model()
    else:
        advisor()