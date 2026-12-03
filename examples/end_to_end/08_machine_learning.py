"""Guided classification workflow: quality gate, comparison, training, final test."""

from _data import customers

from aidatasetkit import AIDataFacade

data = customers(400, seed=11)
train, test = data.iloc[:320], data.iloc[320:]

ai = AIDataFacade(target="churn", id_column="customer_id", task="classification",
                  positive_label="yes")
ai.load(train, test)
ai.check_quality()
ai.prepare()
ranking = ai.compare_models(models=["logistic_regression", "decision_tree"])
print(ranking.to_frame()[["model"]].head())
ai.select_model("logistic_regression")   # the choice stays explicit
ai.train()
final = ai.evaluate_final()              # the one independent estimate
print("test f1", round(final.report["f1"].value, 3))
print(ai.predict_test().to_frame().head(3))
