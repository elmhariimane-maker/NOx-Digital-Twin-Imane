NOx DIGITAL TWIN — VERSION INTERFACE PRÊTE À LANCER
=====================================================

1) Décompressez tout le ZIP dans un dossier simple, par exemple :
   C:\Users\hp\Downloads\NOx_Digital_Twin_Imane_READY

2) Ouvrez CE dossier dans VS Code :
   File > Open Folder > choisissez le dossier qui contient app.py ET requirements.txt.

3) Dans VS Code : Terminal > New Terminal.
   Vérifiez que le terminal se termine par :
   ...\NOx_Digital_Twin_Imane_READY>

4) Exécutez :
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python -m streamlit run app.py

5) Ouvrez http://localhost:8501 si le navigateur ne s'ouvre pas automatiquement.
   Ne fermez pas le terminal pendant l'utilisation. Ctrl+C arrête l'application.

OPTION SIMPLE :
Double-cliquez sur LANCER.bat. Il crée l'environnement, installe les dépendances et lance l'interface.

IMPORTANT — SIMULATEUR OFFICIEL :
L'archive reçue de votre part ne contenait pas simulateurs.py. Le tableau de bord fonctionne en mode
DÉMONSTRATION avec données synthétiques. Le code du projet académique (main.py) est conservé,
mais il exige le fichier simulateurs.py officiel fourni par l'enseignant. Copiez ce fichier sans
le modifier dans ce dossier, à côté de main.py, avant d'exécuter :
   python verifier.py
   python main.py

Ne présentez pas les résultats de démonstration comme des résultats obtenus avec le simulateur officiel.
