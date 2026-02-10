# **Plan détaillé pour le projet LunarLander (1 mois)**

---

# **Semaine 1 — Mise en place & Q-learning discret**

**Objectifs :**

* Installer l’environnement discret
* Implémenter Q-learning tabulaire
* Tester la convergence de base

**Étapes :**

1. **Installer l’environnement et packages**

   * `gymnasium`
   * `numpy`, `matplotlib` pour tracés
   * S’assurer que LunarLander-v2 discret fonctionne

2. **Implémenter Q-learning tabulaire**

   * Discrétiser l’espace d’état en grilles (ex : 10×10×10×10…)
   * Initialiser Q-table à 0
   * Politique epsilon-greedy : ε = 0.1 initial
   * Fonction de reward standard de l’environnement

3. **Tester un run rapide (baseline)**

   * 500–1000 épisodes
   * Tracer **reward moyen par épisode**
   * Observer si la politique commence à apprendre

4. **Variations à tester**

   * Epsilon : 0.05 / 0.1 / 0.2 / ε decay
   * Gamma : 0.9 / 0.95 / 0.99

**Courbes à tracer** :

* Reward moyen par épisode pour chaque ε
* Reward moyen par épisode pour chaque γ
* Longueur moyenne des épisodes

**Livrables de la semaine** :

* Q-table fonctionnelle
* Graphiques de convergence de base

---

Voici un **plan de travail clair, réaliste et académique pour la Semaine 2**, cohérent avec ce que tu as déjà fait en Semaine 1 et parfaitement aligné avec un projet de Master 1 en RL.

Le plan est structuré **jour par jour**, avec :

* objectifs scientifiques,
* ce qu’il faut implémenter,
* expériences à lancer,
* courbes à produire,
* critères précis pour savoir si les résultats sont corrects.

---

# **Semaine 2 — Sarsa & Deep Q-Learning**

**Comparaison des approches tabulaires et à approximation de fonction sur LunarLander**

---

## **Objectif global de la semaine**

* Comparer **Q-learning (off-policy)**, **Sarsa (on-policy)** et **Deep Q-Learning**
* Mettre en évidence :

  * l’effet du *on-policy vs off-policy*,
  * les limites du tabulaire,
  * l’apport de l’approximation par réseau de neurones
* Préparer la transition vers PPO / A2C (Semaine 3)

---

## **Jour 1 — Implémentation de SARSA (tabulaire)**

### Objectifs

* Implémenter SARSA avec exactement la **même discrétisation** que Q-learning
* Assurer une comparaison équitable

### À implémenter

* Politique ε-greedy
* Mise à jour SARSA :
  [
  Q(s,a) \leftarrow Q(s,a) + \alpha \big(r + \gamma Q(s', a') - Q(s,a)\big)
  ]
* Paramètres fixes :

  * α = 0.1
  * γ = 0.95
  * ε = 0.1

### Expériences

* 2000 épisodes
* Seed fixée (comparabilité)

### Résultats attendus (sanity check)

* Reward moyen **plus stable** que Q-learning
* Convergence plus lente
* Moins de pics de reward extrêmes

### À sauvegarder

* Reward par épisode
* Longueur d’épisode

---

## **Jour 2 — Étude de l’exploration dans SARSA**

### Objectifs

* Étudier l’impact de l’exploration **on-policy**

### Expériences

* ε constant = 0.1
* ε décroissant (exponentiel)
* 2000 épisodes

### Courbes à tracer

* Reward moyen par épisode
* Variance du reward
* Longueur moyenne d’épisode

### Analyse attendue

* ε decay → meilleure convergence finale
* ε constant → plus de stabilité mais plafond plus bas

---

## **Jour 3 — Implémentation du Deep Q-Learning (DQN)**

### Objectifs

* Abandonner la discrétisation
* Introduire l’approximation par réseau de neurones

### Architecture recommandée (suffisante)

* Entrée : état (8)
* Dense(128) + ReLU
* Dense(128) + ReLU
* Output : 4 Q-values (actions discrètes)

### Composants obligatoires

* Experience Replay
* Target Network (soft ou hard update)
* Politique ε-greedy avec décroissance

### Paramètres initiaux

* Learning rate = 1e-3
* γ = 0.99
* Batch size = 64
* Replay buffer ≥ 50 000

### Sanity check

* Reward initial très négatif
* Après 500–1000 épisodes : amélioration visible
* Pas de divergence (loss stable)

---

## **Jour 4 — Entraînement et tuning du DQN**

### Objectifs

* Obtenir une politique fonctionnelle
* Observer stabilité et convergence

### Expériences

* 3000–5000 épisodes
* ε initial = 1.0 → ε final = 0.05
* Comparer :

  * target update tous les 500 steps
  * vs soft update (τ ≈ 0.005)

### Courbes à tracer

* Reward moyen (moving average)
* Loss du réseau
* Longueur d’épisode

### Résultats attendus

* Reward moyen positif (>0)
* Épisodes plus courts et plus stables
* Variance plus faible que tabulaire

---

## **Jour 5 — Comparaison globale et analyse**

### Objectifs

* Comparer **Q-learning / SARSA / DQN**

### Courbes comparatives

1. Reward moyen par épisode (3 algos)
2. Variance du reward
3. Histogramme des longueurs d’épisode

### Analyse qualitative à rédiger

* Stabilité
* Vitesse de convergence
* Généralisation
* Limites du tabulaire

---

**Livrables finaux — Semaine 2**

* Graphiques comparatifs clairs
* Table récapitulative des performances
* Analyse écrite (1–1.5 pages) :

  * on-policy vs off-policy
  * tabulaire vs deep RL
* Conclusion intermédiaire :

  > motivation du passage aux méthodes policy-based

---

# **Semaine 3 — PPO sur LunarLanderContinuous-v2**

**Objectifs :**

* Passer au cas continu
* Implémenter PPO 
* Tester convergence et influence des hyperparamètres

**Étapes :**

1. **Préparer l’environnement continu**

   * LunarLanderContinuous-v3
   * Vérifier dimensions de l’état et des actions

2. **Implémenter PPO**

   * Réseau policy + valeur (par défaut 2×64 ou 2×128)
   * Paramètres initiaux : lr=3e-4, gamma=0.95, clip=0.2
   * Au debut: jouer aleatoiremenet afin de capturer le comportement sans entrainement ( pendant 100 episodes)
   * faire l'entrainement (dans l'entraiment apres chaque 100 episodes, faire une validation pour voir comment il joue apres un entrainement). Note: l'entrainement et l'evaluation ici sans human render.
   * a la fin de l'entrainement: faire jour l'agent en mode human.
   * Mesure le temps d'entrainement et de validation
  

3. **Expériences à tester**

   * Learning rate : 1e-3, 3e-4, 1e-4
   * Gamma : 0.95 / 0.99
   * Clip : 0.1 / 0.2 / 0.3

4. **Courbes à tracer**

   * Reward moyen par épisode
   * Écart-type des rewards
   * Nombre d’épisodes pour atteindre un reward cible (ex: 200 points)
   * les courbes doivent tjr commencer de episode 0. 

**Livrables de la semaine :**

* PPO fonctionnel sur Continuous
* Graphiques d’apprentissage pour différents hyperparamètres

---

# **Semaine 4 — A2C, comparaison & rapport**

**Objectifs :**

* Implémenter A2C 
* Comparer PPO vs A2C (policy-based)
* Faire le rapport complet

**Étapes :**

1. **Implémenter A2C**

   * Paramètres par défaut : réseau 2×64 ou 2×128
   * Gamma : 0.99
   * Learning rate : 3e-4

2. **Expériences à tester**

   * Sensibilité aux gamma et learning rate
   * Comparaison stabilité / reward final vs PPO

3. **Comparaison complète**

   * Cas discret : Q-learning / Sarsa / Double Q-learning
   * Cas continu : PPO vs A2C
   * Graphiques :

     * Reward moyen par épisode
     * Convergence / stabilité
     * Nombre d’épisodes pour atteindre un seuil

4. **Rédaction du rapport**

   * Introduction + objectifs
   * Méthodes : Q-learning, Sarsa, Double Q, PPO, A2C
   * Expériences : hyperparamètres et observations
   * Comparaisons et analyses
   * Conclusion : quels algos marchent mieux et pourquoi

**Livrables de la semaine :**

* Graphiques comparatifs discret vs continu
* Discussion sur convergence, stabilité, sensibilité aux hyperparamètres
* Rapport final prêt à rendre

---

## ✅ Résumé pratique du plan

* **Semaines 1-2** : Cas discret → Q-learning, Sarsa, deep Q-learning
* **Semaines 3-4** : Cas continu → PPO, A2C + rédaction du rapport
* **Courbes principales à tracer** : reward moyen, longueur épisode, écart-type, comparaison politiques finales
* **Hyperparamètres à explorer** : epsilon, gamma (discret), learning rate, gamma, clip (continu)
