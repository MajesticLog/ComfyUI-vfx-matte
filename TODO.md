# À faire

État au 2 décembre 2026. Les étapes en attente de validation sont marquées *(à valider)*.

## Générateur de simulations (étape 1)

### Fait
- Compilation locale de FLIP Fluids 1.8.9 (MSVC, sans Alembic).
- `blender/water_fx_gen.py` :
  - un impact tiré au sort, bake FLIP, rendu Cycles en EXR multicouche ;
  - 6 calques : `full`, `object`, `fx_spray`, `fx_foam`, `water`, `fx_full` (FX sans l'objet).
- Ciels HDRI CC0 (Poly Haven) : soleil masqué dans les reflets, sans lampe soleil.
- Cadrage d'après l'emprise de l'effet :
  - `fit` : tout l'effet est dans l'image ;
  - `close` : cadrage serré ;
  - format portrait ou paysage, choisi au hasard.
- Raccord sans marche entre le bassin simulé et la mer lointaine : anneau au niveau mesuré, avec bouche-trou visible des seuls rayons caméra.
- Lot de test de 5 tentacules à résolution 128, au format complet :
  - 35 à 45 min par simulation ;
  - calques vérifiés sur des planches EXR.

### Prochaines étapes
1. **Nouveaux types d'impact** dans `blender/impacts.py` *(à valider)* :
   - `tentacle_slap` : la tentacule sort, se dresse, puis fouette l'eau à plat (collerette, gerbes en couronne) ;
   - `drop` : un objet qui tombe, avec hauteur, angle et forme tirés au hasard (sphère, bloc, forme irrégulière), puis flotte ou coule ;
   - test : 2 graines par type à résolution 128, avec planches EXR.
2. **Lot final à résolution 192** *(à valider)* :
   - environ 40 simulations : 18 sorties de tentacule, 12 frappes, 10 chutes ;
   - environ 55 min par simulation, soit 4 à 5 nuits ;
   - variante à 48 images au lieu de 72 : environ 25 h au total.
3. **Points à surveiller ou à régler** :
   - la houle qui atteint le bord du bassin s'arrête net contre la mer plate. C'est une limite du domaine de 10 m. On l'accepte si la surface est remplacée au compositing ; sinon, il faut un domaine plus grand ;
   - en cadrage `close`, la caméra entre parfois dans la gerbe et l'objet est masqué. Il faudrait borner la distance ;
   - l'aspect de l'écume et des embruns, et la quantité d'embruns selon la résolution ;
   - quelques reflets ponctuels très intenses ;
   - le calque `water` contient le reflet de l'objet : le garder, ou le séparer dans une passe dédiée ;
   - des passes d'ombre et de reflet (outils de passes de FLIP Fluids).

## Composition et dérive (fin de l'étape 1)
- Script de composition des calques sur des plaques d'océan, avec une dérive de type LTX :
  - décalage colorimétrique / LUT ;
  - grain différent ;
  - léger warp ;
  - surface d'eau remplacée.
- Sorties par échantillon : `plate`, `composite`, `alpha_spray`, `fx_premult`, `foam_mask`, `water_mask`.
- Plaques : rushes personnels ou clips CC0, avec les licences notées clip par clip (*à décider*).

## Ensuite
- Étape 2 : réseau de matting léger conditionné par la plaque, entraîné sur le dataset.
- Autres effets, avec un format de sortie commun :
  - fumée, feu et explosions avec Mantaflow ;
  - pluie, brouillard et foudre en procédural.
- Pack de nœuds ComfyUI produisant des passes séparées pour Nuke.
- Plan W5C :
  - test d'import Nuke des passes ;
  - porte de « blancheur » éventuelle pour le voile sur la mer.
