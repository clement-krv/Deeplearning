"""
00 - Test de la webcam
----------------------
Objectif : verifier qu'OpenCV accede bien a la webcam avant la collecte.
Lance une fenetre affichant le flux video en direct.

Commande : python 00_test_webcam.py
Touche 'q' pour quitter.
"""
import cv2

# 0 = premiere webcam detectee. Sous Windows, CAP_DSHOW evite les lenteurs
# d'ouverture de la camera.
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERREUR : impossible d'ouvrir la webcam.")
    print("Verifie qu'aucune autre application (Teams, Zoom...) ne l'utilise.")
    raise SystemExit(1)

print("Webcam ouverte. Appuie sur 'q' pour quitter.")

while True:
    ret, frame = cap.read()   # ret = succes de la lecture, frame = image
    if not ret:
        print("ERREUR : lecture d'une image echouee.")
        break

    cv2.putText(frame, "Test webcam - 'q' pour quitter", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Test Webcam", frame)

    # waitKey(1) : attend 1 ms ; & 0xFF pour compatibilite ; ord('q') = touche q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()            # libere la webcam
cv2.destroyAllWindows()  # ferme les fenetres OpenCV
print("Webcam fermee correctement.")
