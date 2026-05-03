from flask import Flask, render_template, request
from utils.predict import predict_ckd

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        form_data = {
            "age": request.form.get("age"),
            "bp": request.form.get("bp"),
            "sg": request.form.get("sg"),
            "al": request.form.get("al"),
            "su": request.form.get("su"),
            "rbc": request.form.get("rbc"),
            "pc": request.form.get("pc"),
            "pcc": request.form.get("pcc"),
            "ba": request.form.get("ba"),
            "bgr": request.form.get("bgr"),
            "bu": request.form.get("bu"),
            "sc": request.form.get("sc"),
            "sod": request.form.get("sod"),
            "pot": request.form.get("pot"),
            "hemo": request.form.get("hemo"),
            "pcv": request.form.get("pcv"),
            "wc": request.form.get("wc"),
            "rc": request.form.get("rc"),
            "htn": request.form.get("htn"),
            "dm": request.form.get("dm"),
            "cad": request.form.get("cad"),
            "appet": request.form.get("appet"),
            "pe": request.form.get("pe"),
            "ane": request.form.get("ane")
        }

        model_name = request.form.get("model_name", "rf")
        result = predict_ckd(form_data, model_name=model_name)

        return render_template(
            "index.html",
            prediction=result["prediction"],
            probability=result["probability"],
            selected_model=model_name
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=f"Prediction error: {str(e)}",
            selected_model=request.form.get("model_name", "rf")
        )


if __name__ == "__main__":
    app.run(debug=True)