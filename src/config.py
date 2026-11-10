"""
Konfiguracja połączenia z Neo4j.

Wartości można nadpisać zmiennymi środowiskowymi (np. NEO4J_PASSWORD),
żeby nie trzymać hasła w kodzie, ale na potrzeby projektu domyślne wystarczą.
"""
import os

USE_NEO4J = os.getenv("USE_NEO4J", "1") == "1"   # 0 = tryb awaryjny na plikach CSV
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "biblioteka123")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")
