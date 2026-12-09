# Contrôle d'un robot redondant avec MGI et architecture de commande parallèle

Commande en position d'un robot manipulateur redondant à 7 ddl de type **Kuka LWR** en **Julia**, avec simulation sous **CoppeliaSim**. Le modèle géométrique inverse (MGI) est calculé par optimisation non linéaire, puis intégré dans une architecture temps réel à trois tâches cadencées, distribuées sur trois cœurs.

## Contenu du projet

| Fichier | Rôle |
|---|---|
| `main.jl` | Version séquentielle : MGI par optimisation, commande cinématique inverse (MCI), génération de chemin avec évitement d'obstacles, exécution sur le robot, mesures de temps |
| `main_parallel.jl` | Architecture à 3 tâches cadencées (chemin, MGI, envoi) distribuées sur 3 processus avec `Distributed` |
| `lib-robotique.jl` | Modèle du Kuka LWR (paramètres DH, MGD, jacobienne, CoM, conversions d'angles d'Euler)|
| `lib-CSim.jl` | Interface Julia vers CoppeliaSim via la remote API (`ccall`)|
| `KUKA_LWR.ttt` | Scène CoppeliaSim du robot Kuka LWR |
| `report.tex` | Rapport LaTeX du TP |

## Prérequis

- Julia v1.10
- CoppeliaSim, avec la scène `KUKA_LWR.ttt`
- La legacy remote API de CoppeliaSim (`.dll`, `.so` ou `.dylib` selon le système), copiée dans le répertoire du projet
- Packages Julia :

```julia
using Pkg
Pkg.add(["Optim", "JuMP", "Ipopt", "Plots", "SharedArrays"])
```

`LinearAlgebra`, `Statistics`, `Distributed` et `Libdl` font partie de la bibliothèque standard.

## Configuration

Les chemins sont écrits en dur dans `main.jl` et `main_parallel.jl`. Avant le premier lancement, il faut les adapter à votre machine :

```julia
PATHCSIM = "/path_to_working_directory/";  # chemin vers le répertoire du projet
```

La connexion à CoppeliaSim se fait sur `127.0.0.1:5555`.

## Utilisation

1. Lancer CoppeliaSim et ouvrir la scène `KUKA_LWR.ttt`.
2. Lancer le script voulu depuis le répertoire du projet :

```bash
julia main.jl            # version séquentielle
julia main_parallel.jl   # version à 3 tâches sur 3 cœurs
```

Les scripts démarrent et arrêtent eux-mêmes la simulation.

### `main.jl`

Par défaut, le script génère un chemin entre `Posinit` et `Pref` en évitant les obstacles, trace le chemin, puis l'exécute sur le robot en affichant les temps d'exécution du MGI et de `setjointposition`.

- `optimize(f, θinit, LBFGS())` : MGI sans contraintes
- `optimize(f, θmin, θmax, θinit, IPNewton())` : MGI avec limites articulaires
- `inverseKinematicsPos(...)` : commande cinématique inverse (pseudo-inverse de la jacobienne)

### Jeux de test

Trois jeux de test sont fournis sous forme de lignes commentées, à activer en commentant/décommentant `Pref` et `obstacles` dans `main.jl` (ou `Pos_B` et `obstacles` dans `main_parallel.jl`) :

| Test | Pos_ref (m) | Remarque |
|---|---|---|
| Ligne droite (énoncé) | `[0.15, -0.0379, 0.5]` | Deux obstacles de l'énoncé |
| Principalement horizontal | `[0.6, -0.0379, 0.3]` | 5 obstacles |
| Principalement vertical | `[-0.3668, -0.0379, 0.1]` | 4 obstacles |

La position initiale est `Pos_init = [-0.3668, -0.0379, 0.8634]` m, obtenue avec
`θinit = [0.143019, -0.109465, -0.011994, -1.1788, -0.154233, 0.93555, 0.264868]` rad.

## Méthode

### MGI par optimisation

```
min  || Pos_ref - Pos(θ) ||²      sous   θ_min <= θ <= θ_max
 θ
```

Le robot a 7 ddl pour une tâche de position de dimension 3, la solution dépend donc de la condition initiale. Deux solveurs sont utilisés : `LBFGS` (sans contraintes, avec saturation `clamp` des résultats dans les limites réelles) et `IPNewton` (avec contraintes).

### Génération de chemin

Le chemin est un polynôme de degré 5 `z(x)` dans le plan (x, z), calculé avec JuMP et Ipopt :

- changement de repère lié au segment AB, pour traiter de la même façon les déplacements horizontaux, verticaux et obliques.
- critère : minimiser la somme des carrés des coefficients d'ordre 2 à 5 (chemin le plus proche de la droite).
- contraintes de non collision avec des cercles, imposées en 50 points.
- multi-start sur la pente initiale (-60°, 0°, +60°), on garde la meilleure solution.

Chaque point du chemin est converti en consigne articulaire par le MGI, avec démarrage à chaud sur le point précédent.

### Architecture à 3 tâches (`main_parallel.jl`)

```
 Proc 1 (maitre)     Proc 2            Proc 3            Proc 4
 utilisateur         task_path         task_MGI          task_send
                     Te = 0.05 s       Te = 0.05 s       Te = 0.05 s

 [ Pref ] ---------> genere le chemin
                     avance d'un point
                          |
                          v
                     [ Pcur ] -------> LBFGS + clamp
                                              |
                                              v
                                         [ theta ] ----> setjointposition
                                                                |
                                                                v
                                                          CoppeliaSim
```

Les variables entre crochets sont des `SharedVector`, chacune n'ayant qu'un seul écrivain. Chaque tâche est cadencée par un `Timer`. Le processus maître modifie `Pref` selon un scénario (A vers B, puis B vers A).

## Résultats principaux

Mesures sur AMD Ryzen 5 5600H, Debian 13 (moyennes, détails dans le rapport) :

| Opération | `main.jl` (séquentiel) | `main_parallel.jl` |
|---|---|---|
| MGI (un appel) | 0.72 ms | 1.27 ms |
| `path_generator` (3 initialisations) | 120.8 ms | 107.5 ms |
| Une résolution Ipopt | 34.7 ms | 34.75 ms |
| `setjointposition` | 0.011 ms | 0.017 ms |

Périodes effectives en parallèle (période nominale 50 ms) : `task_send` 50.096 ms, `task_MGI` 51.351 ms, `task_path` 50.477 ms en moyenne.

## Limites connues

- Seul l'effecteur évite les obstacles, pas le reste du corps du robot.
- Le sol n'est pas modélisé comme un obstacle.
- Le problème est plan : `y` doit rester constant entre le départ et l'arrivée.
- Les limites articulaires ne sont pas prises en compte dans la génération de chemin, mais appliquées par saturation après le MGI.
- Les vitesses et accélérations articulaires maximales ne sont pas prises en compte.
- Un changement de la seule composante `y` de `Pref` n'est pas suivi par le chemin.

## Auteur

MUSUMECI Lucas, MEA5, Polytech Montpellier.

FRAISSE Philippe, LIRMM, pour les librairies `lib-robotique.jl` et `lib-CSim.jl`.