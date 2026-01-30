from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def show_metrics(y_true, y_pred, manager):
    print(classification_report(y_true, y_pred, digits=3))
    cm_inference = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_inference, display_labels=manager.global_facies_map.keys())
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title("Confusion Matrix – Test Set")
    plt.show()
