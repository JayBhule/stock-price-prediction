import os
from datetime import datetime
from tensorflow.keras.models import load_model
import model_building


def load_or_train(model_path, mode, X_train, y_train, X_test, y_test, input_shape):

    retrained = False

    # If user selected Load but model does not exist → train automatically
    if mode == "Load Saved Model (Fast)" and os.path.exists(model_path):

        model = load_model(model_path)
        trained_date = datetime.fromtimestamp(os.path.getmtime(model_path))

    else:
        model = model_building.build_model(input_shape)

        model.fit(
            X_train,
            y_train,
            epochs=10,
            batch_size=32,
            validation_data=(X_test, y_test),
            verbose=0
        )

        model.save(model_path)

        trained_date = datetime.now()
        retrained = True

    return model, trained_date, retrained
