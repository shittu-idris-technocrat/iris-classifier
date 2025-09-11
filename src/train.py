def main():
    from sklearn.datasets import load_iris

    iris = load_iris()
    X = iris.data
    y = iris.target
    print (iris.feature_names, iris.target_names)

    # Split into training and test sets:
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42)

    from sklearn.tree import DecisionTreeClassifier
    model = DecisionTreeClassifier(random_state=42)

    model.fit(X_train, y_train)

    # making prediction
    y_pred = model.predict(X_test)

    # print the first five predicted species and the first five actual species to confrim what we are doing
    print("Prediction:",y_pred[:5])
    print("Prediction", y_test[:5])

    # Evaluating the Model
    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy", accuracy)

    from sklearn.neighbors import KNeighborsClassifier
    model2 = KNeighborsClassifier(n_neighbors=5)
    model2.fit(X_train, y_train)
    y_pred2 = model2.predict(X_test)
    print("k-NN accuracy:", accuracy_score(y_test, y_pred2))

    # Get the folder where the notebook is saved
    notebook_dir = os.path.dirname(os.path.abspath("__file__"))  # for scripts
    # In Jupyter, use this instead:
    notebook_dir = os.getcwd()

    # Full path to outputs folder
    output_folder = os.path.join(notebook_dir, "outputs")
    os.makedirs(output_folder, exist_ok=True)

# function to save confusion matrix
def save_confusion_matrix(y_true, y_pred):
    # Ensure outputs folder exists in notebook directory
    output_folder = os.path.join(os.getcwd(), "outputs")
    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, "confusion_matrix.png")

    # Create confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Create a new figure explicitly
    fig, ax = plt.subplots(figsize=(6,6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues, ax=ax)  # plot on the figure’s axes

    # Save the figure
    fig.savefig(output_path)
    plt.close(fig)

    print(f"✅ Confusion matrix saved at {output_path}")

    print(y_test[:5])
    print(y_pred[:5])

save_confusion_matrix(y_test, y_pred)

# Step 10: Save the trained model
def save_model(model, filename="outputs/model.joblib"):

    # Save the model
    joblib.dump(model, filename)
    print(f"✅ Model saved at {filename}")
save_model(model)

if __name__ == "__main__":
    main()

