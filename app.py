from flask import Flask, render_template, request
import numpy as np
import joblib
import matplotlib.pyplot as plt

app = Flask(__name__)

model = joblib.load("model/loan_model.pkl")
scaler = joblib.load("model/scaler.pkl")
# threshold = joblib.load("model/threshold.pkl")
low_threshold, high_threshold = joblib.load("model/thresholds.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    income = float(request.form["income"])
    loan = float(request.form["loan"])
    credit = float(request.form["credit"])
    months = float(request.form["months"])
    credit_lines = float(request.form["credit_lines"])
    interest = float(request.form["interest"])
    term = float(request.form["term"])

    # calculate DTIRatio
    dti = loan / income

    features = np.array([[
        age,
        income,
        loan,
        credit,
        months,
        credit_lines,
        interest,
        term,
        dti
    ]])

    scaled = scaler.transform(features)

    probs = model.predict_proba(scaled)[0]

    recovery_prob = probs[0]
    default_prob = probs[1]
    
    # Set threshold (IMPORTANT)
    # threshold = 0.6   # you can try 0.6 or 0.65

    # if default_prob > threshold:
    #     outcome = "Loan Likely to Default"
    #     probability = default_prob * 100
    # else:
    #     outcome = "Loan Likely to be Recovered"
    #     probability = recovery_prob * 100

    # if recovery_prob > default_prob:
    #     outcome = "Loan Likely to be Recovered"
    #     probability = recovery_prob * 100
    # else:
    #     outcome = "Loan Likely to Default"
    #     probability = default_prob * 100
    
    # if default_prob > threshold:
    #     outcome = "Loan Likely to Default"
    #     probability = default_prob * 100
    # else:
    #     outcome = "Loan Likely to be Recovered"
    #     probability = recovery_prob * 100
    
    confidence = abs(default_prob - recovery_prob)

    if default_prob >= high_threshold and default_prob > recovery_prob:
        outcome = "Loan Declined"
        reason = "High probability of default"

    elif default_prob < low_threshold:
        outcome = "Loan Approved"
        reason = "Low probability of default"

    else:
        outcome = "Needs Review"
        if confidence < 0.1:
            reason = "Model prediction is uncertain"
        else:
            reason = "Moderate risk detected"
    #------------------final dynamic threshold logic----------------
    # calculate confidence
    # confidence = abs(default_prob - recovery_prob)
    #------------working on dynamic thresholds final----------------
    # decision logic using dynamic thresholds
    # if default_prob >= high_threshold:
    #     outcome = "Loan Declined"
    #     reason = "High probability of default"

    # elif default_prob < low_threshold:
    #     outcome = "Loan Approved"
    #     reason = "Low probability of default"

    # else:
    #     if confidence < 0.1:
    #         outcome = "Needs Review"
    #         reason = "Model prediction is uncertain"
    #     else:
    #         outcome = "Needs Review"
    #         reason = "Moderate risk detected"
    #------------------------------------------
    #-----------------------------------------finishing up dynamic threshold logic----------------
    probability = default_prob * 100
    #---------------------------------------
    # dashboard plot
    plt.figure(figsize=(6,3))

    plt.subplot(1,2,1)
    plt.bar(["Income","Loan"],[income,loan])
    plt.title("Income vs Loan")

    plt.subplot(1,2,2)
    plt.bar(["Recovery","Default"],[recovery_prob*100,default_prob*100])
    plt.title("Prediction Probability")

    plt.tight_layout()
    plt.savefig("static/dashboard.png")
    plt.close()

    return render_template(
        "index.html",
        prediction=outcome,
        reason=reason,   
        prob=round(probability,2),
        graph="static/dashboard.png"
    )

if __name__ == "__main__":
    app.run(debug=True)