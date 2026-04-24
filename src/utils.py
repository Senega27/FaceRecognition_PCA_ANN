from sklearn.metrics import accuracy_score
import numpy as np

def test_model(model, X_test, y_test):
    y_pred = model.predict(X_test.T)
    return accuracy_score(y_test, y_pred)


def detect_imposter(model, X_test_proj, threshold=0.6):
    probs = model.predict_proba(X_test_proj.T)
    max_probs = np.max(probs, axis=1)

    predictions = []
    for i, prob in enumerate(max_probs):
        if prob < threshold:
            predictions.append("Unknown")
        else:
            predictions.append(np.argmax(probs[i]))

    return predictions