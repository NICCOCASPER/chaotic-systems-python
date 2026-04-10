import pygame
import numpy as np
import random
import sys

# --- 1. CONFIGURACIÓN GLOBAL Y CONSTANTES ---

ANCHO, ALTO = 1200, 850             # Dimensiones de la ventana principal
PANEL_W = 380                       # Ancho del panel de control derecho
ESPACIO_SIM_W = ANCHO - PANEL_W     # Espacio libre para la simulación

# Paleta de colores estilo "Cyberpunk" (Neon)
COLOR_FONDO = (3, 3, 10)            # Azul casi negro
COLOR_NEON_V = (57, 255, 20)        # Verde flúor
COLOR_NEON_R = (255, 20, 147)       # Rosa/Rojo neón
COLOR_NEON_C = (0, 255, 255)        # Cian neón
COLOR_PANEL = (15, 15, 25)          # Fondo del panel lateral
COLOR_TEXTO = (210, 230, 255)       # Blanco azulado para lectura

# Identificadores de estado para la máquina de estados del programa
ESTADO_MENU = "MENU"
ESTADO_GAS = "GAS"
ESTADO_LORENZ = "LORENZ"
ESTADO_PENDULO = "PENDULO"

# --- 2. CLASES DE INTERFAZ (UI) ---

class Boton:
    """Gestiona la creación, dibujo y detección de clics de botones."""
    def __init__(self, x, y, w, h, texto, accion, color=(40, 50, 100), mini=False):
        self.rect = pygame.Rect(x, y, w, h)   # Área del botón
        self.texto = texto                    # Texto a mostrar
        self.accion = accion                  # Valor que devuelve al ser pulsado
        self.color = color                    # Color base
        # Fuente adaptable según el tamaño del botón
        self.fuente = pygame.font.SysFont("Verdana", 12 if mini else 16, bold=True)

    def dibujar(self, pantalla):
        """Dibuja el botón con un efecto de 'hover' (cambio de color al pasar el mouse)."""
        mouse_pos = pygame.mouse.get_pos()
        # Si el ratón está encima, el color brilla más
        col = (80, 100, 200) if self.rect.collidepoint(mouse_pos) else self.color
        
        pygame.draw.rect(pantalla, col, self.rect, border_radius=8)           # Fondo
        pygame.draw.rect(pantalla, (255, 255, 255), self.rect, 2, border_radius=8) # Borde
        
        txt_img = self.fuente.render(self.texto, True, (255, 255, 255))
        pantalla.blit(txt_img, txt_img.get_rect(center=self.rect.center))

# --- 3. MOTORES FÍSICOS (SISTEMAS CAÓTICOS) ---


class MotorLorenz:
    """Implementa el Atractor de Lorenz (Caos meteorológico)."""
    def __init__(self):
        self.reset()
        self.offset_x, self.offset_y = ESPACIO_SIM_W // 2, ALTO // 2 + 50 # Centrado
        self.zoom = 12.0
        # Constantes clásicas de Edward Lorenz
        self.sigma, self.rho, self.beta = 10.0, 28.0, 8.0/3.0

    def reset(self):
        """Reinicia la posición de la 'mariposa'."""
        self.x, self.y, self.z = 0.1, 0.0, 0.0
        self.puntos = [] # Lista para almacenar la trayectoria (estela)

    def actualizar(self, pausado):
        """Calcula el siguiente punto usando el método de Euler para EDOs."""
        if not pausado:
            dt = 0.01 # Paso de tiempo
            # Ecuaciones diferenciales de Lorenz
            dx = self.sigma * (self.y - self.x) * dt
            dy = (self.x * (self.rho - self.z) - self.y) * dt
            dz = (self.x * self.y - self.beta * self.z) * dt
            
            self.x += dx; self.y += dy; self.z += dz
            # Guardamos la posición proyectada en 2D para dibujarla
            self.puntos.append((self.offset_x + self.x * self.zoom, self.offset_y + self.y * self.zoom))
            # Limitamos la estela para no saturar la memoria
            if len(self.puntos) > 2500: self.puntos.pop(0)

    def dibujar(self, pantalla):
        """Dibuja la línea continua de la trayectoria."""
        if len(self.puntos) > 2:
            pygame.draw.lines(pantalla, COLOR_NEON_R, False, self.puntos, 2)

class Particula:
    """Representa una molécula individual en el sistema de Gas Ideal."""
    def __init__(self, envase):
        self.radio = 7
        # Posición aleatoria dentro de los límites del envase
        self.pos = np.array([float(random.randint(envase.left+20, envase.right-20)),
                             float(random.randint(envase.top+20, envase.bottom-20))])
        # Velocidad inicial aleatoria
        self.vel = np.array([random.uniform(-3, 3), random.uniform(-3, 3)])
        self.color = (random.randint(100,255), random.randint(150,255), 255)

    def actualizar(self, envase):
        """Mueve la partícula y gestiona rebotes elásticos con las paredes."""
        self.pos += self.vel
        for i in range(2): # 0 para X, 1 para Y
            lim_min = [envase.left, envase.top][i] + self.radio
            lim_max = [envase.right, envase.bottom][i] - self.radio
            if self.pos[i] < lim_min or self.pos[i] > lim_max:
                self.vel[i] *= -1 # Inversión de velocidad (rebote)
                self.pos[i] = np.clip(self.pos[i], lim_min, lim_max)

class PenduloDoble:
    """Simulación física del péndulo doble mediante ecuaciones de Lagrange."""
    def __init__(self):
        self.L1, self.L2 = 160, 160     # Longitud de los brazos
        self.M1, self.M2 = 15, 15       # Masas de las esferas
        self.G = 9.8                    # Gravedad
        self.offset_x, self.offset_y = ESPACIO_SIM_W // 2, 250
        self.reset()

    def reset(self):
        """Ángulos iniciales (ligeramente diferentes para mostrar sensibilidad)."""
        self.th1, self.th2 = np.pi/2, np.pi/2.1
        self.w1, self.w2 = 0.0, 0.0     # Velocidades angulares
        self.trazo = []                 # Estela del péndulo inferior

    def actualizar(self, pausado):
        """Ecuaciones complejas de aceleración angular para péndulo doble."""
        if pausado: return
        dt = 0.15
        
        # Estas fórmulas se derivan de la mecánica lagrangiana (acoplamiento no lineal)
        num1 = -self.G * (2 * self.M1 + self.M2) * np.sin(self.th1)
        num2 = -self.M2 * self.G * np.sin(self.th1 - 2 * self.th2)
        num3 = -2 * np.sin(self.th1 - self.th2) * self.M2
        num4 = self.w2**2 * self.L2 + self.w1**2 * self.L1 * np.cos(self.th1 - self.th2)
        den1 = self.L1 * (2 * self.M1 + self.M2 - self.M2 * np.cos(2 * self.th1 - 2 * self.th2))
        acc1 = (num1 + num2 + num3 * num4) / den1
        
        num5 = 2 * np.sin(self.th1 - self.th2)
        num6 = self.w1**2 * self.L1 * (self.M1 + self.M2)
        num7 = self.G * (self.M1 + self.M2) * np.cos(self.th1)
        num8 = self.w2**2 * self.L2 * self.M2 * np.cos(self.th1 - self.th2)
        den2 = self.L2 * (2 * self.M1 + self.M2 - self.M2 * np.cos(2 * self.th1 - 2 * self.th2))
        acc2 = (num5 * (num6 + num7 + num8)) / den2
        
        self.w1 += acc1 * dt; self.w2 += acc2 * dt
        self.th1 += self.w1 * dt; self.th2 += self.w2 * dt
        
        # Calcular posición X,Y final para el dibujo de la estela
        p2 = (int(self.offset_x + self.L1*np.sin(self.th1) + self.L2*np.sin(self.th2)),
              int(self.offset_y + self.L1*np.cos(self.th1) + self.L2*np.cos(self.th2)))
        self.trazo.append(p2)
        if len(self.trazo) > 400: self.trazo.pop(0)

    def dibujar(self, pantalla):
        """Dibuja los brazos, las masas y la estela caótica."""
        p0 = (self.offset_x, self.offset_y) # Punto de anclaje
        p1 = (int(p0[0] + self.L1*np.sin(self.th1)), int(p0[1] + self.L1*np.cos(self.th1)))
        p2 = (int(p1[0] + self.L2*np.sin(self.th2)), int(p1[1] + self.L2*np.cos(self.th2)))
        
        if len(self.trazo) > 2: pygame.draw.lines(pantalla, COLOR_NEON_R, False, self.trazo, 2)
        pygame.draw.line(pantalla, (255, 255, 255), p0, p1, 4)
        pygame.draw.line(pantalla, (255, 255, 255), p1, p2, 4)
        pygame.draw.circle(pantalla, COLOR_NEON_C, p1, 12)
        pygame.draw.circle(pantalla, COLOR_NEON_V, p2, 12)

# =============================================================================
# --- 4. FUNCIONES DE RENDERIZADO DE INFO ---
# =============================================================================
def render_info_completa(pantalla, titulo, desarrollo):
    """Dibuja un panel de información detallado con las ecuaciones explicadas."""
    rect = pygame.Rect(50, 50, 700, 750)
    pygame.draw.rect(pantalla, (10, 20, 40), rect, border_radius=15)
    pygame.draw.rect(pantalla, COLOR_TEXTO, rect, 2, border_radius=15)
    
    f_tit = pygame.font.SysFont("Arial", 28, bold=True)
    f_body = pygame.font.SysFont("Arial", 18)
    
    pantalla.blit(f_tit.render(titulo, True, COLOR_NEON_C), (rect.x+30, rect.y+30))
    
    y_off = rect.y + 80
    for linea in desarrollo: # Escribe cada línea del texto explicativo
        img = f_body.render(linea, True, (240, 240, 240))
        pantalla.blit(img, (rect.x+30, y_off))
        y_off += 30

# =============================================================================
# --- 5. BUCLE PRINCIPAL Y GESTIÓN DE EVENTOS ---
# =============================================================================
def ejecutar():
    pygame.init()
    ventana = pygame.display.set_mode((ANCHO, ALTO))
    pygame.display.set_caption("Laboratorio Caótico Pro")
    reloj = pygame.time.Clock()
    
    # Fuentes para ecuaciones y etiquetas
    f_ecu = pygame.font.SysFont("Courier New", 18, bold=True)
    f_lab = pygame.font.SysFont("Arial", 16)
    f_tit = pygame.font.SysFont("Arial", 30, bold=True)

    # Variables de control de la aplicación
    estado, mostrar_info, pausado = ESTADO_MENU, False, False
    envase_gas = pygame.Rect(50, 100, 700, 650) # Rectángulo del contenedor de gas
    particulas = [Particula(envase_gas) for _ in range(40)]
    lorenz, pendulo = MotorLorenz(), PenduloDoble()

    # Superficie especial para crear el efecto de 'estela' (motion blur)
    surf_blur = pygame.Surface((ANCHO, ALTO))
    surf_blur.set_alpha(20); surf_blur.fill(COLOR_FONDO)

    # Definición de Botones de Menú
    btn_menu = [Boton(ANCHO//2-175, 350, 350, 60, "GAS IDEAL", ESTADO_GAS),
                Boton(ANCHO//2-175, 430, 350, 60, "ATRACTOR LORENZ", ESTADO_LORENZ),
                Boton(ANCHO//2-175, 510, 350, 60, "PÉNDULO DOBLE", ESTADO_PENDULO)]
    
    # Controles específicos del Gas
    btn_gas = [
        Boton(ANCHO-350, 240, 50, 35, "-", "p_sub", mini=True), Boton(ANCHO-100, 240, 50, 35, "+", "p_add", mini=True),
        Boton(ANCHO-350, 300, 50, 35, "<<", "v_sub", mini=True), Boton(ANCHO-100, 300, 50, 35, ">>", "v_add", mini=True),
        Boton(ANCHO-350, 360, 50, 35, "[-]", "b_sub", mini=True), Boton(ANCHO-100, 360, 50, 35, "[+]", "b_add", mini=True)
    ]

    # Botones comunes a todas las simulaciones
    btn_comunes = [Boton(ANCHO-340, 620, 300, 55, "INFORMACIÓN Y ECUACIONES", "info", (0, 80, 80)),
                   Boton(ANCHO-340, 690, 300, 55, "PAUSA / PLAY", "pausa", (100, 80, 0)),
                   Boton(ANCHO-340, 760, 300, 55, "VOLVER AL MENÚ", "back", (150, 40, 40))]

    # Diccionario de explicaciones teóricas
    DESARROLLOS = {
        "GAS": ["Teoría Cinética de los Gases:", "1. Los choques son elásticos (conservan energía).", "2. P * V = n * R * T", "3. El caos surge de la cantidad masiva de interacciones.", "", "Ecuación de estado:", "PV = NkT"],
        "LORENZ": ["Ecuaciones Diferenciales de Lorenz:", "dx/dt = σ(y - x)", "dy/dt = x(ρ - z) - y", "dz/dt = xy - βz", "", "Parámetros estándar:", "σ=10, ρ=28, β=8/3"],
        "PENDULO": ["Lagrangiano del Péndulo Doble:", "L = T - V", "Derivadas de Euler-Lagrange generan dos ecuaciones de", "segundo orden acopladas altamente no lineales.", "La aceleración depende de sin(θ1 - θ2)."]
    }

    # --- BUCLE INFINITO ---
    while True:
        # Dibujamos fondo (con estela si hay simulación activa)
        if estado != ESTADO_MENU: ventana.blit(surf_blur, (0,0))
        else: ventana.fill(COLOR_FONDO)

        # Captura de eventos del teclado y ratón
        for e in pygame.event.get():
            if e.type == pygame.QUIT: pygame.quit(); sys.exit()
            
            if e.type == pygame.MOUSEBUTTONDOWN:
                if estado == ESTADO_MENU:
                    for b in btn_menu:
                        if b.rect.collidepoint(e.pos): 
                            estado = b.accion; mostrar_info = False; pausado = False
                else:
                    for b in btn_comunes:
                        if b.rect.collidepoint(e.pos):
                            if b.accion == "back": estado = ESTADO_MENU
                            if b.accion == "info": mostrar_info = not mostrar_info
                            if b.accion == "pausa": pausado = not pausado
                    
                    # Lógica de los botones de control de Gas
                    if estado == ESTADO_GAS:
                        for b in btn_gas:
                            if b.rect.collidepoint(e.pos):
                                if b.accion == "p_add": particulas.append(Particula(envase_gas))
                                if b.accion == "p_sub" and len(particulas)>1: particulas.pop()
                                if b.accion == "v_add": # Aumentar temperatura
                                    for p in particulas: p.vel *= 1.2
                                if b.accion == "v_sub": # Disminuir temperatura
                                    for p in particulas: p.vel *= 0.8
                                if b.accion == "b_add": envase_gas.inflate_ip(30, 30)
                                if b.accion == "b_sub": envase_gas.inflate_ip(-30, -30)

        # --- ACTUALIZACIÓN Y DIBUJO DE FÍSICA ---
        if estado == ESTADO_GAS:
            if not pausado and not mostrar_info:
                for p in particulas: p.actualizar(envase_gas)
            pygame.draw.rect(ventana, COLOR_NEON_V, envase_gas, 3, border_radius=10)
            for p in particulas: pygame.draw.circle(ventana, p.color, p.pos.astype(int), 7)
            
        elif estado == ESTADO_LORENZ:
            lorenz.actualizar(pausado or mostrar_info)
            lorenz.dibujar(ventana)
            
        elif estado == ESTADO_PENDULO:
            pendulo.actualizar(pausado or mostrar_info)
            pendulo.dibujar(ventana)

        # --- INTERFAZ DE USUARIO (GUI) ---
        if estado != ESTADO_MENU:
            # Fondo del panel lateral
            pygame.draw.rect(ventana, COLOR_PANEL, (ANCHO-PANEL_W, 0, PANEL_W, ALTO))
            ventana.blit(f_tit.render(f"SISTEMA: {estado}", True, COLOR_TEXTO), (ANCHO-330, 40))
            
            # Dibujo de ecuaciones simplificadas en el panel lateral
            y_ecu = 120
            pygame.draw.line(ventana, COLOR_TEXTO, (ANCHO-350, 110), (ANCHO-30, 110))
            if estado == ESTADO_LORENZ:
                ventana.blit(f_ecu.render("dx/dt = σ(y-x)", True, COLOR_NEON_R), (ANCHO-330, y_ecu))
                ventana.blit(f_ecu.render("dy/dt = x(ρ-z)-y", True, COLOR_NEON_R), (ANCHO-330, y_ecu+30))
                ventana.blit(f_ecu.render("dz/dt = xy - βz", True, COLOR_NEON_R), (ANCHO-330, y_ecu+60))
                
            elif estado == ESTADO_GAS:
                ventana.blit(f_ecu.render("P·V = n·R·T", True, COLOR_NEON_V), (ANCHO-330, y_ecu))
                for b in btn_gas: b.dibujar(ventana)
                ventana.blit(f_lab.render(f"Partículas: {len(particulas)}", True, COLOR_TEXTO), (ANCHO-260, 245))
                ventana.blit(f_lab.render("Velocidad", True, COLOR_TEXTO), (ANCHO-260, 305))
                ventana.blit(f_lab.render("Tamaño Caja", True, COLOR_TEXTO), (ANCHO-260, 365))
            elif estado == ESTADO_PENDULO:
                ventana.blit(f_ecu.render("L = T - V", True, COLOR_NEON_C), (ANCHO-330, y_ecu))
                ventana.blit(f_ecu.render("Acoplamiento No Lineal", True, (150,150,150)), (ANCHO-330, y_ecu+30))

            # Dibujo de botones generales y ventana de información si está activa
            for b in btn_comunes: b.dibujar(ventana)
            if mostrar_info: 
                render_info_completa(ventana, f"TEORÍA: {estado}", DESARROLLOS[estado])

        # Dibujo del Menú Principal
        if estado == ESTADO_MENU:
            ventana.blit(f_tit.render("LABORATORIO CAÓTICO AVANZADO", True, COLOR_NEON_V), (ANCHO//2-250, 200))
            for b in btn_menu: b.dibujar(ventana)

        pygame.display.flip() # Actualiza la pantalla
        reloj.tick(60)        # Limita a 60 FPS

# Iniciar la aplicación
ejecutar()