from flask import Flask, render_template, request
from flask_cors import CORS, cross_origin
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load models
clf_model = joblib.load("Model_C/tree_cla.joblib")
reg_model = joblib.load("Model_R/best_rf.joblib")

# Load scalers
scaleAbsences = joblib.load("scalers/scaleAbsences.joblib")
scaleAge = joblib.load("scalers/scaleAge.joblib")
scaleEdu = joblib.load("scalers/scaleEdu.joblib")
scaleGrade = joblib.load("scalers/scaleGrade.joblib")
scaleTime = joblib.load("scalers/scaleTime.joblib")

def yn_encode(data):
    if data == "yes":
        return 1
    else:
        return 0

def encoding_data(data):
    data["schoolsup"] = data["schoolsup"].apply(yn_encode)
    data["famsup"] = data["famsup"].apply(yn_encode)
    data["paid"] = data["paid"].apply(yn_encode)
    data["activities"] = data["activities"].apply(yn_encode)
    data["nursery"] = data["nursery"].apply(yn_encode)
    data["higher"] = data["higher"].apply(yn_encode)
    data["internet"] = data["internet"].apply(yn_encode)
    data["romantic"] = data["romantic"].apply(yn_encode)

    #columns = ["school", "sex", "address", "famsize", "Pstatus", "guardian"]
    print(data["school"][0])
    if data["school"][0] == "GP":
        data["school_GP"] = 1
        data["school_MS"] = 0
    else:
        data["school_GP"] = 0
        data["school_MS"] = 1

    if data["sex"][0] == "F":
        data["sex_F"] = 1
        data["sex_M"] = 0
    else:
        data["sex_F"] = 1
        data["sex_M"] = 0


    if data["address"][0] == "R":
        data["address_R"] = 1
        data["address_U"] = 0
    else:
        data["address_R"] = 0
        data["address_U"] = 1

    if data["famsize"][0] == "GT3":
        data["famsize_GT3"] = 1
        data["famsize_LE3"] = 0
    else:
        data["famsize_GT3"] = 0
        data["famsize_LE3"] = 1

    if data["Pstatus"][0] == "A":
        data["Pstatus_A"] = 1
        data["Pstatus_T"] = 0
    else:
        data["Pstatus_A"] = 0
        data["Pstatus_T"] = 1

    if data["guardian"][0] == "father":
        data["guardian_father"] = 1
        data["guardian_mother"] = 0
        data["guardian_other"] = 0
    elif data["guardian"][0] == "mother":
        data["guardian_father"] = 0
        data["guardian_mother"] = 1
        data["guardian_other"] = 0
    else:
        data["guardian_father"] = 0
        data["guardian_mother"] = 0
        data["guardian_other"] = 1

    data.drop(["school", "sex", "address", "famsize", "Pstatus", "guardian"], axis=1, inplace=True)

    return data

def scaling_data(data):
    data["G3"] = 0
    scaled_time = scaleTime.transform(data[["traveltime", "studytime"]])
    scaled_edu = scaleEdu.transform(data[["Medu", "Fedu", "failures"]])
    scaled_grade = scaleGrade.transform(data[["G1", "G2", "G3"]])
    scaled_age = scaleAge.transform(data[["age"]])
    scaled_absences = scaleAbsences.transform(data[["absences"]])

    scaled_time = pd.DataFrame(scaled_time, columns=["traveltime", "studytime"])

    data["traveltime"] = scaled_time["traveltime"]
    data["studytime"] = scaled_time["studytime"]

    scaled_edu = pd.DataFrame(scaled_edu, columns=["Medu", "Fedu", "failures"])

    data["Medu"] = scaled_edu["Medu"]
    data["Fedu"] = scaled_edu["Fedu"]
    data["failures"] = scaled_edu["failures"]

    scaled_grade = pd.DataFrame(scaled_grade, columns=["G1", "G2", "G3"])

    data["G1"] = scaled_grade["G1"]
    data["G2"] = scaled_grade["G2"]

    scaled_age = pd.DataFrame(scaled_age, columns=["age"])

    data["age"] = scaled_age["age"]

    scaled_absences = pd.DataFrame(scaled_absences, columns=["absences"])

    data["absences"] = scaled_absences["absences"]

    data.drop("G3", axis=1, inplace=True)
    return data

# Home route
def get_features_from_form(form):
    # features = [
    #     form["school"], form["sex"], int(form["age"]), form["address"], form["famsize"],
    #     form["Pstatus"], int(form["Medu"]), int(form["Fedu"]), form["Mjob"], form["Fjob"],
    #     form["reason"], form["guardian"], int(form["traveltime"]), int(form["studytime"]), int(form["failures"]),
    #     form["schoolsup"], form["famsup"], form["paid"], form["activities"], form["nursery"],
    #     form["higher"], form["internet"], form["romantic"], int(form["famrel"]), int(form["freetime"]),
    #     int(form["goout"]), int(form["Dalc"]), int(form["Walc"]), int(form["health"]), int(form["absences"]),
    #     int(form["G1"]), int(form["G2"])
    # ]

    features = [
        form["school"], form["sex"], int(form["age"]), form["address"], form["famsize"],
        form["Pstatus"], int(form["Medu"]), int(form["Fedu"]), form["guardian"], int(form["traveltime"]),
        int(form["studytime"]), int(form["failures"]), form["schoolsup"], form["famsup"], form["paid"],
        form["activities"], form["nursery"], form["higher"], form["internet"], form["romantic"],
        int(form["absences"]), int(form["G1"]), int(form["G2"])
    ]
    return features

@app.route("/")
def index():
    return render_template("form.html")

@app.route("/predict", methods=["POST"])
@cross_origin()
def predict():
    test = False

    if request.content_type == "application/json":
        test = True
        form_data = request.json
    else:
        form_data = request.form

    try:
        data = get_features_from_form(form_data)

        df_input = pd.DataFrame([data], columns=[
            "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
            "guardian", "traveltime", "studytime", "failures",
            "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic",
            "absences", "G1", "G2"
        ])

        df_input = encoding_data(df_input)
        df_input = scaling_data(df_input)
        classification = clf_model.predict(df_input)[0]
        result_clf = "Pass" if classification == 1 else "Fail"

        regression = pd.DataFrame()
        regression["G1"] = [0]
        regression["G2"] = [0]
        regression["G3"] = [reg_model.predict(df_input)[0]]
        regression = scaleGrade.inverse_transform(regression)

        result_reg = f"Predicted final grade: {regression[0][2]}"

        if(test):
            return result_clf

        return render_template("result.html", result_clf=result_clf, result_reg=result_reg)
    except Exception as e:
        return f"Une erreur est survenue : {e}"

@app.route("/predict_cls", methods=["POST"])
@cross_origin()
def predict_cls():
    test = False

    if request.content_type == "application/json":
        test = True
        form_data = request.json
    else:
        form_data = request.form

    try:
        data = get_features_from_form(form_data)

        df_input = pd.DataFrame([data], columns=[
            "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
            "guardian", "traveltime", "studytime", "failures",
            "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic",
            "absences", "G1", "G2"
        ])

        df_input = encoding_data(df_input)
        df_input = scaling_data(df_input)
        classification = clf_model.predict(df_input)[0]
        result_clf = "Pass" if classification == 1 else "Fail"

        if (test):
            return result_clf

        return render_template("result.html", result_clf=result_clf, result_reg=None)
    except Exception as e:
        return f"Une erreur est survenue : {e}"

@app.route("/predict_reg", methods=["POST"])
@cross_origin()
def predict_reg():
    test = False

    if request.content_type == "application/json":
        test = True
        form_data = request.json
    else:
        form_data = request.form

    try:
        data = get_features_from_form(form_data)

        df_input = pd.DataFrame([data], columns=[
            "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
            "guardian", "traveltime", "studytime", "failures",
            "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic",
            "absences", "G1", "G2"
        ])

        df_input = encoding_data(df_input)
        df_input = scaling_data(df_input)

        regression = pd.DataFrame()
        regression["G1"] = [0]
        regression["G2"] = [0]
        regression["G3"] = [reg_model.predict(df_input)[0]]
        regression = scaleGrade.inverse_transform(regression)

        result_reg = f"Predicted final grade: {regression[0][2]}"

        if (test):
            return f"{regression[0][2]:.2f}"

        return render_template("result.html", result_clf=None, result_reg=result_reg)
    except Exception as e:
        return f"Une erreur est survenue : {e}"

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=8002)
