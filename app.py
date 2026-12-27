
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

# Modeli ve ölçekleyiciyi yükle
kayitli_veri = joblib.load("anne_sagligi_modeli.pkl")

model = kayitli_veri["model"]
scaler = kayitli_veri["scaler"]

ozellikler = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate"
]

# Web uygulamasının ana sayfası
@app.route("/")
def ana_sayfa():
    return send_from_directory("static", "index.html")


# Modelden tahmin alma
@app.route("/predict", methods=["POST"])
def tahmin():
    try:
        veriler = request.get_json()

        giris = [
            float(veriler["Age"]),
            float(veriler["SystolicBP"]),
            float(veriler["DiastolicBP"]),
            float(veriler["BS"]),
            float(veriler["BodyTemp"]),
            float(veriler["HeartRate"])
        ]

        veri = pd.DataFrame([giris], columns=ozellikler)

        veri_scaled = scaler.transform(veri)

        sonuc = model.predict(veri_scaled)[0]
        olasiliklar = model.predict_proba(veri_scaled)[0]

        return jsonify({
            "tahmin": str(sonuc),
            "olasiliklar": {
                str(sinif): round(float(olasilik), 4)
                for sinif, olasilik in zip(model.classes_, olasiliklar)
            }
        })

    except Exception as hata:
        return jsonify({"hata": str(hata)}), 400


if __name__ == "__main__":
    app.run(debug=True)
