from flask import Flask, render_template, request
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# 3 inputs: [hours, sleep, focus]
X = np.array([
    [1, 6, 5],
    [2, 5, 6],
    [3, 6, 6],
    [4, 7, 7],
    [5, 6, 8],
    [6, 7, 8],
    [7, 8, 9],
    [8, 7, 9]
])

y = np.array([35, 40, 50, 55, 65, 70, 80, 85])

model = LinearRegression()
model.fit(X, y)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    graph_path = None

    if request.method == "POST":
        hours_input = request.form["hours"]
        sleep_input = request.form["sleep"]
        focus_input = request.form["focus"]

        if hours_input == "" or sleep_input == "" or focus_input == "":
            prediction = "Please enter all values"
        else:
            hours = float(hours_input)
            sleep = float(sleep_input)
            focus = float(focus_input)

            prediction = model.predict([[hours, sleep, focus]])[0]

            # Graph
            plt.figure()
            plt.scatter(X[:, 0], y)
            plt.plot(X[:, 0], model.predict(X))
            plt.scatter(hours, prediction)

            if not os.path.exists("static"):
                os.makedirs("static")

            graph_path = "static/graph.png"
            plt.savefig(graph_path)
            plt.close()

    slope1 = round(model.coef_[0], 2)
    slope2 = round(model.coef_[1], 2)
    slope3 = round(model.coef_[2], 2)
    intercept = round(model.intercept_, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        graph=graph_path,
        slope1=slope1,
        slope2=slope2,
        slope3=slope3,
        intercept=intercept
    )

# 🔥 IMPORTANT FIX FOR RENDER
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
    app.run(debug=True)
