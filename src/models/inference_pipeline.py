import mlflow.pyfunc
import pandas as pd


class RentPricePipeline(mlflow.pyfunc.PythonModel):
    """
    Bundles the fitted cleaning_pipeline + preprocessor + trained model
    into one object, so loading "the model" later also loads its exact
    preprocessing steps -- no separate preprocessor file to keep track of.
    """

    def __init__(self, cleaning_pipeline, preprocessor, model):
        self.cleaning_pipeline = cleaning_pipeline
        self.preprocessor = preprocessor
        self.model = model

    def predict(self, context, model_input: pd.DataFrame):
        df = model_input.copy()

        # HouseTypeExtractor derives house_type from a URL via regex
        # (villa/maison -> villa, studio -> studio, else -> appartement).
        # At inference there's no real URL, so we fabricate one that
        # contains the keyword the user actually specified -- this keeps
        # us on the exact same code path used during training.
        if "url" not in df.columns:
            df["url"] = df["house_type"].apply(
                lambda t: f"https://placeholder.local/{t}"
            )

        df_clean = self.cleaning_pipeline.transform(df)
        X = self.preprocessor.transform(df_clean)
        preds = self.model.predict(X)
        return preds
