# Auftrag für die Cloud-Maschine

1. `bash start.sh auftraege/probe.json` als Hintergrundbefehl starten und warten, bis er fertig ist (kann 10 bis 60 Minuten dauern). Das Skript installiert Python-Pakete, lädt das Zeichenmodell (gut 4 GB von huggingface.co), zeichnet `bilder/kagemori-cloud.png` und schreibt Zeit und Speicherspitze nach `messung.txt`.
2. Das Bild kurz ansehen.
3. `bilder/kagemori-cloud.png` und `messung.txt` auf dem Branch `ergebnis-probe` committen und pushen. Kein Pull Request.
4. In zwei Sätzen auf Deutsch melden: Zeit je Bild, Speicherspitze, Anzahl Prozessoren.

Am Auftrag und am Skript nichts ändern, dasselbe Bild gibt es schon vom PC zum Vergleich. Ist huggingface.co gesperrt oder reicht der Speicher nicht: nichts umgehen, sondern den genauen Fehler in `messung.txt` schreiben, pushen und melden.
