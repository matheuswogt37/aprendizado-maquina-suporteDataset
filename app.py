from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("modelo_logistico.pkl")
preprocessor = joblib.load("preprocessor.pkl")
freq_maps = joblib.load("freq_maps.pkl")

def apply_frequency_encoding(df):
    for col, mapping in freq_maps.items():
        df[col] = df[col].map(mapping).fillna(0)
    return df

def create_dataframe(form):
    return pd.DataFrame([{
        "Título": form["titulo"],
        "Requerente - Requerente": form["requerente"],
        "Categoria": form["categoria"],
        "descricao": form["descricao"]
    }])

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        try:
            df = create_dataframe(request.form)

            # aplicar encoding manual
            df = apply_frequency_encoding(df)

            # transformar
            X = preprocessor.transform(df)

            # prever
            pred = model.predict(X)

            prediction = pred[0]

        except Exception as e:
            prediction = f"Erro: {e}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)