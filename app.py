from flask import Flask, render_template, request
import pickle
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    hours = float(request.form['hours'])
    attendance = float(request.form['attendance'])

    prediction = model.predict([[hours, attendance]])[0]

    # Create chart
    plt.bar(['Predicted Marks'], [prediction])
    plt.ylim(0, 100)

    if not os.path.exists("static"):
        os.makedirs("static")

    chart_path = "static/chart.png"
    plt.savefig(chart_path)
    plt.close()

    return render_template(
        "index.html",
        result=round(prediction, 2),
        chart=True
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

