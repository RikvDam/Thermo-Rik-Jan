# NB 5: Arbeid

```{warning}
Vergeet niet naar main te gaan, te pullen, een nieuwe branch te maken vanaf main en daarin verder te werken!
```

## Doelen

Nu we de microscopische grootheden van de moleculen hebben verbonden aan de macroscopische grootheden van het gas kunnen we de thermodynamica van het gas echt bestuderen met onze simulatie. In dit werkblad kijken we hoe de temperatuur en de druk veranderen onder invloed van een zuiger die het volume verandert. 

Eerst herhalen we de delen van de code die we nodig hebben:

- klasse voor het deeltje met bijbehorende functies
- variabelen en randcondities van de controle volume
- functies voor (een lijst) deeltjes

Daarna voegen we code toe voor de dynamiek van de zuiger:

- zuiger implementeren in volume en dynamische formules

En vervolgens:
- bestuderen van temperatuur en druk als functie van volume
- onderzoeken of we terug kunnen keren naar startcondities

In onderstaande animatie laten we het proces zien dat je gaat programmeren.

<!-- ```{iframe} 
YT van an

``` -->

## Laden van eerdere code

We beginnen weer met de noodzakelijke pakketten en de constanten. Daar voegen we nu een constante aan toe: de startsnelheid van de zuiger. 

% ```{exercise} Startwaardes
% :label: ex-arbeid-01
% Neem de constanten die je in het vorige werkblad hebt gekozen hieronder over. Let op dat de snelheid van de zuiger tien maal zo laag is als de startsnelheid van de deeltjes.
%  ```

```python
# ruimte voor uitwerking

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.optimize import curve_fit

BOX_SIZE_0 = 10              # Hoogte en lengte startvolume in nm
N = 40                       # Aantal deeltjes
V_0 = 0.4                    # Startsnelheid van deeltjes in nm per ps
RADIUS = 0.3                 # Straal van moleculen in nm
DT = 0.1 * RADIUS / V_0      # Tijdstap in ps (kort om geen botsing te missen)
V_PISTON_0 = -0.1 * V_0      # Startsnelheid van zuiger 
# (negatief betekent zowel links als rechts naar binnen gericht)

```

Zoals altijd laden we de klasse voor de gasmoleculen en de functies voor hun onderlinge interactie:

```python
# ruimte voor uitwerking

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.optimize import curve_fit

BOX_SIZE_0 = 10              # Hoogte en lengte startvolume in nm
N = 40                       # Aantal deeltjes
V_0 = 0.4                    # Startsnelheid van deeltjes in nm per ps
RADIUS = 0.3                 # Straal van moleculen in nm
DT = 0.1 * RADIUS / V_0      # Tijdstap in ps (kort om geen botsing te missen)
V_PISTON_0 = -0.1 * V_0      # Startsnelheid van zuiger 
# (negatief betekent zowel links als rechts naar binnen gericht)
```

```python
class ParticleClass:
    def __init__(self, m, v, r, R):
        """ maakt een deeltje (constructor) """
        self.m = m                         
        self.v = np.array(v, dtype=float)  
        self.r = np.array(r, dtype=float)  
        self.R = R

    def update_position(self):
        """ verandert positie voor één tijdstap """
        self.r += self.v * DT 
            
    @property
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
    
def collide_detection(p1: ParticleClass, p2: ParticleClass) -> bool:
    """ Geeft TRUE als de deeltjes overlappen """
    dx = p1.r[0]-p2.r[0]
    dy = p1.r[1]-p2.r[1]
    rr = p1.R + p2.R
    return  dx**2+dy**2 < rr**2 

def particle_collision(p1: ParticleClass, p2: ParticleClass):
    """ past snelheden aan uitgaande van overlap """
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)
    # Als deeltjes van elkaar weg bewegen dan geen botsing
    if dot_product >= 0: # '='-teken voorkomt ook problemen als delta_r == \vec{0}
        return
    distance_squared = np.dot(delta_r, delta_r) 
    # Botsing oplossen volgens elastische botsing in 2D
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r
```

Het volume en de randvoorwaarden zullen we moeten aanpassen aan onze simulatie met bewegende zuiger: Het volume zal nu niet meer altijd een vierkant zijn. 

```{figure} ../figures/zuiger.png
:width: 50%

De simulatie bestaat uit een volume met links en rechts een bewegende wand: de zuiger.
```

Laten we aannemen dat de zuiger altijd in de horizontale richting verplaatst en het volume symmetrisch houdt ten opzichte van de oorsprong, d.w.z. er is een zuiger aan de linker wand die een tegengestelde verplaatsing heeft aan die in de rechter wand. 

Een aantal van de grootheden die we tot nu toe constant hielden, worden in deze simulatie variabel. Dat komt doordat de verplaatsing van de zuiger zorgt voor een verandering (zoals een verandering in de afmeting van het volume). We maken daarom eerst een aantal variabelen aan die bij het volume horen:

```python
box_height = BOX_SIZE_0     # hoogte van beheersvolume
box_length = BOX_SIZE_0     # breedte van beheersvolume
impulse_outward = 0.0       # totale stoot van deeltjes naar buiten gericht
pressure = 0.0              # druk in beheersvolume
v_piston = V_PISTON_0       # huidige snelheid van zuiger 
work = 0.0                  # arbeid uitgevoerd door gas
```

De functies die bij het volume en de randvoorwaarden horen moeten we een klein beetje aanpassen, zodat we niet langer uitgaan van de constante waarde van de lengte en hoogte. Om de variabelen zoals `box_height` en `box_length` die we hierboven gedefinieerd hebben, later in functies te gebruiken, moeten we ze telkens oproepen met het keyword `global`. Dit is hieronder uitgewerkt. 

```python
def top_down_collision(particle: ParticleClass):
    """ botsingen met wanden onder en boven controleren en totale stoot bepalen """
    global impulse_outward, box_height
    if abs(particle.r[1]) + particle.R > box_height / 2:
        particle.r[1] = np.sign(particle.r[1]) * (box_height/2 - particle.R)
        impulse_outward += abs(particle.momentum[1]) * 2
        particle.v[1] *= -1
    
def left_right_collision(particle: ParticleClass):
    """ botsingen met wanden links en rechts controleren en totale stoot bepalen """
    global impulse_outward, box_length
    if abs(particle.r[0]) + particle.R > box_length / 2:
        particle.r[0] = np.sign(particle.r[0]) * (box_length/2 - particle.R)
        impulse_outward += abs(particle.momentum[0]) * 2
        particle.v[0] *= -1
```

En dan laden we ook alle functies die over de gehele lijst met deeltjes werken, waarbij een paar kleine aanpassingen nodig zijn vanwege de splitsing in het botsen met de wanden. Ook hier roepen we een aantal variabelen met `global` aan.

```{exercise} Startfuncties
:label: ex-arbeid-02
Pas de code voor de temperatuur weer aan naar de code die je in de vorige werkbladen hebt gebruikt.
```

```python
def create_particles(particles):
    """ Leegmaken en opnieuw aanmaken van deeltjes  in lijst """
    global box_length, box_height
    particles.clear()
    for _ in range(N):
        vx = np.random.uniform(-V_0, V_0)
        vy = np.random.choice([-1, 1]) * np.sqrt(V_0**2 - vx**2)        
        x = np.random.uniform(-box_length/2 + RADIUS, box_length/2 - RADIUS)
        y = np.random.uniform(-box_height/2 + RADIUS, box_height/2 - RADIUS)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=[x, y], R=RADIUS))
    
def temperature(particles) -> float:
    temp = 0.0 
    m = 1.0
    f=2
    k = 1.380649 * 10**(-23)
    vtotaal = []
    for p in particles:
        vtotaal.append( (p.v[0]**2)+(p.v[1]**2))
    v = np.mean(vtotaal)
    temp =(m*(v))/(f*k)
    return temp
        
def handle_collisions(particles):
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i+1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])

def handle_walls(particles):
    """ botsing met wanden controleren voor alle deeltjes in lijst en gemiddeld bepaling druk """
    global pressure, impulse_outward, box_height, box_length   # om pressure buiten de functie te kunnen gebruiken
    impulse_outward = 0.0
    for p in particles:
        left_right_collision(p)
        top_down_collision(p)    
    pressure = 0.95 * pressure + 0.05 * impulse_outward / ((2 * box_length + 2 * box_height) * DT) 

def take_time_step(particles):
    """ zet tijdstap voor een lijst deeltjes en verwerk alle botsingen onderling en met wanden """
    for p in particles:
        p.update_position()
    handle_collisions(particles)
    handle_walls(particles)  

```

## Implementeren (symmetrische) zuiger




Voordat we nog meer veranderingen aan de code doorvoeren, moeten we eerst controleren of alles nog werkt. Onderstaande code start met `N` deeltjes en zet 100 tijdsstappen. Daarna worden de posities en de snelheden van de deeltjes grafisch weergegeven. Bij een correct plaatje kunnen we ervan uitgaan dat de code correct is overgenomen van de voorgaande werkbladen. Als het plaatje een foutmelding geeft, kijk dan wat er in jouw versie is misgegaan.

```python
particles = []
create_particles(particles)
for i in range(100):
    take_time_step(particles)

plt.figure()
plt.xlabel('x')
plt.ylabel('y')
plt.gca().set_aspect('equal')
plt.xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
plt.ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)

for p in particles:
    plt.plot(p.r[0], p.r[1], 'k.', ms=25)
    plt.arrow(p.r[0], p.r[1], p.v[0]*DT*30, p.v[1]*DT*30, width=.2*RADIUS,
              head_width=RADIUS, head_length=RADIUS, color='red')
plt.show()
```

Nu implementeren we de zuiger door het toegestane gebied voor de gasdeeltjes bij elke tijdstap te verkleinen met een stap $2v_{\text{piston}}dt$. De factor $2$ is opgenomen omdat zowel de linker als de rechter wand een zuigerwand zijn.  

```python
def take_time_step(particles):
    """ zet tijdstap voor een lijst deeltjes en verwerk alle botsingen onderling en met wanden """
    global box_length, v_piston
    box_length += 2 * v_piston * DT # zowel links als rechts zuiger
    for p in particles:
        p.update_position()
    handle_walls(particles)  
    handle_collisions(particles)
```

Hieronder draaien we een kleine simulatie om te kijken of we de box kleiner zien worden en vervolgens te bestuderen hoe de temperatuur zich gedraagt als functie van het oppervlak/volume. 

% waarschuwing niet meer nodig ten gevolge van publiceren als puur markdown bestand
% ```{warning} 
% Verwijder de cel outputs alvorens te pushen naar GitHub! Het filmpje neemt nogal wat geheugen in!
% ```


```python
# Deel van de animated simulatie
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_aspect('equal')
dot, = ax.plot([], [], 'ro', ms=14);

def init():
    dot.set_data([], [])
    return dot,


# we kiezen het aantal datapunten zodat het volume tot 1/2 van het begin volume reduceert
num_steps = round(1/2 * BOX_SIZE_0 / (2 * -V_PISTON_0 * DT))

particles = []
volumes = np.zeros(num_steps, dtype=float)
temperatures = np.zeros(num_steps, dtype=float)

box_length = BOX_SIZE_0         # zetten zuiger terug
v_piston = V_PISTON_0
create_particles(particles)     # resetten deeltjes     

def update(frame):
    take_time_step(particles)
    dot.set_data([p.r[0] for p in particles], [p.r[1] for p in particles])
    volumes[frame] = box_length * box_height
    temperatures[frame] = temperature(particles)
    return dot,
    
ani = FuncAnimation(fig, update, frames=int(num_steps), init_func=init, blit=True, interval=50)
HTML(ani.to_jshtml())


```

Van deze simulatie kunnen we nu ook plotten hoe de temperatuur afhangt van het volume, maar dan krijgen we een resultaat dat **niet kan** kloppen. De code zoals we die tot nu toe hebben opgesteld, geeft dus geen goede weergave van de natuurkunde. Plot eerst de grafiek met onderstaande code en dan gaan we dit stap voor stap oplossen. 

```python
plt.figure()
plt.xlabel('Volume')
plt.ylabel('Temperature')

plt.plot(volumes, temperatures, '-r')
plt.show()
```

Dit kan inderdaad niet kloppen. Hier zien we dat de temperatuur vrijwel constant is (let op: er kan een vermenigvuldigingsfactor vermeld staan aan de bovenkant van de verticale as). Maar de zuiger voert arbeid uit, op baiss van de wet van behoud van energie betekent zou de temperatuur moet veranderen!

Om het model kloppend te maken moeten we kijken naar de botsing van de deeltjes met de wand. In de vorige werkbladen stonden de wanden stil en veranderde de snelheid van de deeltjes alleen van teken in de component loodrecht op de wand. Nu dat de wanden een zuiger zijn en snelheid hebben, moeten we daarvoor corrigeren.

De snelheid van de deeltjes klapt nog steeds om van teken in het referentiestelsel van de wand, maar omdat de wand beweegt ten opzichte van het volume met snelheid $v_{\text{piston}}$, wordt de snelheid na de botsing anders.

```{exercise} Wandbotsing
:label: ex-arbeid-02a
Pas de code voor de functie `left_right_collisison` hieronder aan. Om het eenvoudiger te maken splitsen we de functie naar een deel voor de linker en een deel voor de rechter wand. Je kan kijken naar de code die hierboven gegeven stond voor stilstaande wanden en die vervolgens aanpassen voor een bewegende wand. De variabelen die je nodig hebt zijn alvast vermeld bij `global`.
```

```python
def left_right_collision(particle: ParticleClass):
    """ verzorgen van botsingen met wand links en rechts, die als zuiger kunnen bewegen """
    global box_length, v_piston, impulse_outward
    if particle.r[0] > box_length/2 - particle.R:
        particle.r[0] = box_length/2 - particle.R
        impulse_outward += 2*particle.m*(particle.v[0]-v_piston)
        particle.v[0] = -particle.v[0] +2*v_piston
        # bereken de waarde voor de positie van het deeltje, de snelheid van het deeltje en de verandering van de totale stoot (impulse_outward) voor de rechter wand
    elif particle.r[0] < -box_length/2 + particle.R:
        # bereken de waarde voor de positie van het deeltje, de snelheid van het deeltje en de verandering van de totale stoot (impulse_outward) voor de linker wand
        particle.r[0] = -box_length/2 + particle.R
        impulse_outward += 2*particle.m*(-particle.v[0]-v_piston)
        particle.v[0] = -particle.v[0] - 2*v_piston
```

Nu moeten we de simulatie opnieuw uitvoeren, om te controleren of de functie die je zojuist hebt opgesteld ook klopt:


```{exercise} Getallen en eenheden
:label: ex-arbeid-03
Voer de code hieronder uit en pas die aan, zodat de getalwaardes op de assen kloppen en de juiste eenheden in de titels van de assen vermeld staan.

Als de grafiek voor de temperatuur niet aan je verwachting voldoet, controleer dan eventueel ook of de deeltjes in de animatie dat wel doen!
```

```python



num_steps = round(1/2 * BOX_SIZE_0 / (2 * -V_PISTON_0 * DT))

particles = []
volumes = np.zeros(num_steps, dtype=float)
temperatures = np.zeros(num_steps, dtype=float)

box_length = BOX_SIZE_0         # zetten zuiger terug
v_piston = V_PISTON_0
create_particles(particles)     # resetten deeltjes 
for i in range(num_steps):
    take_time_step(particles)
    volumes[i] = box_length * box_height
    temperatures[i] = temperature(particles)

plt.figure()
plt.xlabel('Volume')
plt.ylabel('Temperature')

temperatures = np.asarray(temperatures)

m_to_kg = 1.6605e-27 #m = 1.0 u
v_schaal = 1e6 #(nm/ps)**2 naar (m/s)**2
volume_schaal = 1e-18 # nm**2 naar m**2

temperatures_si = np.asarray(temperatures)*m_to_kg*v_schaal
volume_si = np.asarray(volumes)*volume_schaal

plt.plot(volumes, temperatures, '-r', label = "Oud")
plt.legend()
plt.show()
plt.figure()
plt.xlabel('Volume')
plt.ylabel('Temperature')
plt.plot(volume_si, temperatures_si, '-b', label = "SI")
plt.legend()

plt.show()
```

We zien nu een heel duidelijke afhankelijkheid van de temperatuur op het volume, zoals we ook verwachten vanwege de wet van behoud van energie. Een volgende logische stap is of deze grafiek ook daadwerkelijk overeenkomt met onze verwachting, maar daarvoor is het waardevol om ook informatie te halen uit de andere grootheden. 

```{exercise} Druksimulatie
:label: ex-arbeid-04
Maak een simulatie waarin niet de temperatuur, maar de druk als functie van het volume wordt geplot. Gebruik dezelfde waarden voor het aantal tijdstappen en het volume, zoals in de startcode die je hieronder al ziet. 

In dit geval hoef je niet te letten op getallen en eenheden.
```

```python
def create_particles_tijdelijk(particles):
    """ Leegmaken en opnieuw aanmaken van deeltjes  in lijst """
    global box_length, box_height
    particles.clear()
    for _ in range(N_test):
        vx = np.random.uniform(-V_0, V_0)
        vy = np.random.choice([-1, 1]) * np.sqrt(V_0**2 - vx**2)        
        x = np.random.uniform(-box_length/2 + RADIUS, box_length/2 - RADIUS)
        y = np.random.uniform(-box_height/2 + RADIUS, box_height/2 - RADIUS)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=[x, y], R=RADIUS))
    
```

```python
# breid deze code uit met jouw antwoord


num_steps = round(1/2 * BOX_SIZE_0 / (2 * -V_PISTON_0 * DT))
particles = []
volumes = np.zeros(num_steps, dtype=float)
pressures = np.zeros(num_steps, dtype=float)
N_test = 70000
pressure = 0.0
box_length = BOX_SIZE_0         # zetten zuiger terug
v_piston = V_PISTON_0
create_particles(particles)     # resetten deeltjes 

for i in range(num_steps):
    take_time_step(particles)
    volumes[i]=box_height*box_length
    pressures[i] = pressure

plt.figure()
plt.xlabel('Volume')
plt.ylabel('Pressure')
plt.plot(volumes, pressures, '-b')
plt.show()
# PLOT GRAFIEK
```

Als je simulatie klopt heeft deze grafiek de vorm van een machtsfunctie met een negatieve exponent. 

```{exercise} Exponent
:label: ex-arbeid-05
Leg uit welke factor je hier verwacht voor de exponent op basis van de theorie van het boek.

_hint: dit is een experiment waarbij de wanden bewegen en de arbeid dus verandert. We hebben nog geen warmtecontact met de omgeving._
```

```{solution} ex-arbeid-05
-2, want $P \alpha V^{-\gamma}$, ${-\gamma}$ word bepaald door $f$ met formule $\gamma = {(f+2)}\div2$. Omdat f = 2, is $\gamma$ ook 2

```

Zoals al stond vermeld, zie je dat er een structureel verschil zit tussen de waarde die je verwacht en de waarde die je uit de fit krijgt. Dat komt doordat het model dat we hier hebben gebouwd niet voldoet aan de eisen voor een ideaal gas. Zoek op welke eisen er bij een ideaal gas horen en beantwoordt de volgende vraag:

```{exercise} Afwijking
:label: ex-arbeid-07
Wat is de eis voor een ideaal gas waar onze simulatie niet aan voldoet? Wat zou de makkelijkste aanpassing zijn aan onze code, zodat deze _beter_ overeenkomt met de verwachte exponent? (Je hoeft dit niet uit te voeren, maar het mag natuurlijk wel.)
```

```{solution} ex-arbeid-07
Puntdeeltjes zonder eigen significante volume.
Geen onderlinge kracht op elkaar.

makkelijkste:
Radius kleiner maken --> 0.3 is een significante hoeveelheid van de volume. (de tijdstap $\Delta t$ kleiner maken om geen botsingen te missen)

```

```python
# Ruimte voorverificatie als je dat wilt
```

## Eerste hoofdwet
Een goede controle voor de validiteit van onze simulatie is te onderzoeken of deze voldoet aan de eerste hoofdwet van de thermodynamica. 

Omdat er (nog) geen warmte wordt uitgewisseld, moeten we alleen de hoeveelheid arbeid bepalen. De arbeid wordt geleverd door de zuiger(s) op de deeltjes. Dus in de functie waar we de botsingen van de deeltjes met de wand behandelen, kunnen we ook de verrichte arbeid bepalen. De arbeid wordt gegeven door:

$$
    W = \int_1^2 P dV
$$

Net als in het derde Notebook staat $P$ (met hoofdletter) hier voor de druk en $V$ voor het volume. De $1$ staat daarbij voor de begintoestand en de $2$ voor de eindtoestand van het proces. In de differentiaalvorm wordt dit geschreven als:

$$
    \delta W = P dV
$$

Zoals dat in het boek gebeurt, kiezen we voor de notatie met $\delta W$ in plaats van $dW$, om aan te geven dat deze integraal afhankelijk is van het gekozen proces en niet alleen van het begin- en eindpunt. Voor ons experiment, waar het volume niet geleidelijk maar in stapjes verandert, kan je de hoeveelheid arbeid per tijdstip dus herschrijven tot:

$$ 
    \Delta W = P \Delta V \stackrel{2D}{=} P \Delta A = P h v_{\text{piston}}  \Delta t = \frac{\Delta p}{h \Delta t} h v_{\text{piston}} \Delta t = v_{\text{piston}}\Delta p
$$

waarin $h$ de hoogte is van de zuiger. Let op dat $\Delta p$ voor de stoot staat die we in Notebook 3 hebben behandeld. Als je deze afleiding niet kan volgen, kan je in dat notebook de achtergrond nog eens nalezen.

Dit betekent dat we de arbeid per tijdstap in onze code kunnen bepalen op hetzelfde moment dat we de druk bepalen met behulp van de gezamenlijke stoot van de moleculen. Daarvoor moeten we de code voor de functie `left_right_collision` nogmaals aanpassen:

```{exercise} WandbotsingP2
:label: ex-arbeid-07a
Pas de code voor de functie `left_right_collisison` hieronder nogmaals aan. Kopieer eerst de code die je bij de opgave Wandbotsing hebt gemaakt in deze cel en pas deze daarna aan zodat je ook de arbeid berekend. De variabelen die je nodig hebt zijn alvast vermeld bij `global`. _Hint: Natuurlijk mag je een tijdelijke variabele maken, als dat de code eenvoudiger maakt._
```

```python
def left_right_collision(particle: ParticleClass):
    """ verzorgen van botsingen met wand links en rechts, die als zuiger kunnen bewegen """
    global box_length, v_piston, impulse_outward, work
    if particle.r[0] > box_length/2 - particle.R:
            particle.r[0] = box_length/2 - particle.R
            dp = 2 * particle.m * (particle.v[0] - v_piston) #Δp, impulsverandering
            impulse_outward += dp
            work += -v_piston * dp
            particle.v[0] = -particle.v[0] + 2 * v_piston
    elif particle.r[0] < -box_length/2 + particle.R:
        particle.r[0] = -box_length/2 + particle.R
        dp = 2 * particle.m * (-particle.v[0] - v_piston) 
        impulse_outward += dp
        work += -v_piston * dp
        particle.v[0] = -particle.v[0] - 2 * v_piston

```

## Reversibiliteit
Als laatste onderdeel van dit werkblad maken we een eenvoudige cyclus. We comprimeren het volume gedurende 1000 tijdstappen en keren daarna in 1000 gelijke tijdstappen terug naar het startvolume. Net als hierboven plotten we de arbeid tegen de temperatuur om te zien of we blijven voldoen aan de eerste hoofdwet.

```{exercise} Terugkeren
:label: ex-arbeid-10

Een deel van de vorige code kan hergebruikt worden, maar halverwege moeten de richting van de zuigers omdraaien.

Vul de code aan en voor de volledige simulatie uit. Gebruik een verschillende kleur voor de grafiek tijdens de compressie en de decompressie.
```

```python
def simR(n_stappen, piston_v): #simR gekozen voor zekerheid dat deze def niet al bestaat
    global pressure, work, box_length, v_piston
    pressure = 0.0
    work = 0.0
    box_length = BOX_SIZE_0         # zetten zuiger terug
    v_piston = piston_v
    particles = []
    t_compr = []
    W_compr = []
    t_decompr = []
    W_decompr = []

    create_particles(particles) 

    for i in range(n_stappen):
        take_time_step(particles)
        W_compr.append(work*SI_factor)
        t_compr.append(temperature(particles)*SI_factor)

    v_piston = -piston_v
    for i in range(n_stappen):
        take_time_step(particles)
        W_decompr.append(work*SI_factor)
        t_decompr.append(temperature(particles)*SI_factor)
    return (np.array(W_compr), np.array(t_compr)), (np.array(W_decompr), np.array(t_decompr)) 

N_sim = 1000
to_kg = 1.6605e-27
v_naar_ms = 1e6
SI_factor = to_kg*v_naar_ms


(w_c, t_c), (w_dc, t_dc) = simR(N_sim, V_PISTON_0)

fig, (ax1, ax2) = plt.subplots(2, figsize=(10,6))
ax1.plot(w_c, t_c, label = 'compressie')
ax1.legend()
ax2.plot(w_dc, t_dc, label = 'decompressie', c="r")
ax2.invert_xaxis()
ax2.legend()

ax1.set_xlabel("Work ($\\mathrm{J}$)")
ax1.set_ylabel("Temperature ($\\mathrm{K}$)")
ax2.set_xlabel("Work ($\\mathrm{J}$)")
ax2.set_ylabel("Temperature ($\\mathrm{K}$)")
plt.tight_layout()
plt.show()


#EX9, cause why not :)
N_sim_ex9 = 200 #seems to need 200 instead of 400?
(w_c_ex9, t_c_ex9), (w_dc_ex9, t_dc_ex9) = simR(N_sim_ex9, 5* V_PISTON_0)
fig, (ax1,ax2) = plt.subplots(2, figsize=(10,6))
ax1.plot(w_c_ex9, t_c_ex9, label = 'compressie')
ax2.plot(w_dc_ex9, t_dc_ex9, '-r', label = 'decompressie')
ax1.legend()
ax2.legend()
ax2.invert_xaxis()

ax1.set_xlabel("Work ($\\mathrm{J}$)")
ax1.set_ylabel("Temperature ($\\mathrm{K}$)")
ax2.set_xlabel("Work ($\\mathrm{J}$)")
ax2.set_ylabel("Temperature ($\\mathrm{K}$)")
plt.tight_layout()
plt.show()
```

```{exercise} Afhankelijk van snelheid
:label: ex-arbeid-11
Herhaal deze simulatie maar nu met een 5 keer zo hoge snelheid voor de zuiger in beide richtingen. Je hebt dus 5x minder stappen nodig.

Pas het aantal tijdstappen aan tot 400, zodat de zuiger in één 'slag' dezelfde afstand aflegt. 
```

```python
print("Kijk nr opgave 8 "+ '\N{grinning face with smiling eyes}' + ", daarnaast lijkt het alsof jullie tijdstappen = 200 bedoelden? Want 400 geeft me tot de 100000K, wat onredelijk lijkt.")
```

In deze laatste simulatie zie je (bij een correcte code) dat nog altijd netjes wordt voldaan aan de eerste hoofdwet. Ondanks dat, zie je dat het systeem niet terugkeert naar de begintoestand. In het boek wordt dit omschreven in het deel over 'quasi-equilibrium': Processen moeten voldoende traag plaatsvinden zodat er zich een evenwicht kan vormen binnen het gas. Als processen te snel plaatsvinden is er geen sprake van equilibrium en kun je de macroscopische thermodynamische formules niet langer gebruiken. 

```{exercise} Getallen en eenheden hh
:label: ex-arbeid-12
Zorg ervoor dat er in de grafiek hierboven daadwerkelijk SI-eenheden op de assen staan, als je voor je code andere eenheden hebt gekozen. Bekijk ook wat de snelheid van de zuiger in SI-eenheden is. De kwaliteit van onze simulaties is onvoldoende gedetailleerd om echt uitspraken te kunnen doen over non-equilibrium processen, maar het antwoord laat zien dat we ons in het laboratorium niet direct zorgen hoeven maken.
```


```{exercise}
Klaar? Bekijk de twee versies, kies de beste en doe een `Pull Request` naar `Main`. Je partner reviewt de code, doet eventueel suggesties. Je partner is ook degene die uiteindelijke  de Pull Request goed keurt.
```


```{exercise} 🌶 Uitbreiding
In bovenstaande simulatie hebben de twee zuigers een tegengestelde beweging. Maak nu een nieuwe simulatie, waarbij de twee zuigers in dezelfde richting bewegen. Dan verandert het oppervlak van het volume dus niet. (Dit kan in een nieuw werkblad, als je dat fijner vindt)

- Meet de temperatuur van het gas als functie van de verplaatsing van de zuigers. Beweeg de zuigers minimaal over de halve lengte van het volume. 
- Varieer de snelheid van de zuigers en de starttemperatuur van het gas en onderzoek de resultaten.
- Verklaar het gedrag. Doe dit zowel op een microscopisch niveau (met stuiterende balletjes met een impuls en een energie) als op een macroscopisch niveau (met druk, volume en temperatuur)
```

```python

```
