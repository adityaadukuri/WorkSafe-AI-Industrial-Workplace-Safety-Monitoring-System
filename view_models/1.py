"""
import joblib

har_old_model = joblib.load("models/har_activity_model.pkl")
print("old","\n\n",har_old_model)

har_old_param_change = joblib.load("models/har_activity_model_param_change.pkl")
print("old param change","\n\n",har_old_param_change)

har_new_model = joblib.load("models/har_activity_model_subjectwise_v2_new.pkl")
print("new","\n\n",har_new_model)

har_new_model_changed_params = joblib.load("models/har_activity_model_subjectwise_v2_new_changed_params.pkl")
print("new param change", "\n\n", har_new_model_changed_params)
"""
import joblib

artifact = joblib.load("models/har_activity_model.pkl")
print(artifact["version"], artifact["split_type"])

artifact = joblib.load(
    "models/har_activity_model_subjectwise_v2_new_changed_params.pkl"
)
print(artifact["version"], artifact["split_type"])