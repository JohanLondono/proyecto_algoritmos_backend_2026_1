import os
import time
import subprocess
import sys

# Instalar undetected_chromedriver si no está instalado
try:
    import undetected_chromedriver as uc
except ImportError:
    print("Instalando undetected_chromedriver...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "undetected-chromedriver"])
    import undetected_chromedriver as uc

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException, StaleElementReferenceException
from webdriver_manager.chrome import ChromeDriverManager

def setup_driver(download_dir: str) -> webdriver.Chrome:
    """Configura el driver de Chrome para descargas automáticas usando undetected_chromedriver."""
    options = uc.ChromeOptions()
    
    # Preferencias para descargar archivos automáticamente en el directorio especificado
    prefs = {
        "download.default_directory": download_dir,
        "download.prompt_for_download": False,
        "download.directory_upgrade": True,
        "plugins.always_open_pdf_externally": True,  # Evita que los PDFs se abran en el navegador
        "credentials_enable_service": False,
        "profile.password_manager_enabled": False
    }
    options.add_experimental_option("prefs", prefs)
    
    # No headless para permitir interacción humana con captchas
    # options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-infobars")
    options.add_argument("--start-maximized")
    
    # Crear el driver usando undetected_chromedriver
    driver = uc.Chrome(options=options)
    
    # Establecer timeout para cargar páginas
    driver.set_page_load_timeout(60)
    
    return driver

def scrape_acm(query: str, download_dir: str):
    """
    Busca en ACM Digital Library y descarga los resultados. Requiere login manual.
    NOTA: Los selectores de la página pueden cambiar y romper el script.
    """
    print(f"\n--- Iniciando scraping en ACM Digital Library para: '{query}' ---")
    print("Utilizando navegador con tecnología anti-detección para evitar problemas de captcha...")
    
    absolute_download_dir = os.path.abspath(download_dir)
    driver = setup_driver(absolute_download_dir)

    try:
        # 1. NAVEGACIÓN MANUAL PARA LOGIN
        # URL de ACM Digital Library
        login_url = "https://dl.acm.org/"
        driver.get(login_url)

        print("\n" + "="*60)
        print(" ACCIÓN REQUERIDA: Inicia sesión en ACM Digital Library")
        print("="*60)
        print("1. En la ventana del navegador, busca y haz clic en 'Sign In'.")
        print("2. Usa el acceso institucional si está disponible ('Institutional Sign In').")
        print("3. Una vez que el acceso esté validado (verás indicadores de sesión iniciada),")
        input("   vuelve a esta terminal y presiona 'Enter' para continuar...")
        print("="*60 + "\n")

        print("Login detectado. Continuando con la automatización...")

        # 2. Realizar la búsqueda después del login
        # Formatear la consulta para la URL de ACM
        formatted_query = query.replace(' ', '+')
        search_url = f"https://dl.acm.org/action/doSearch?AllField={formatted_query}"
        print(f"Navegando a URL de búsqueda: {search_url}")
        driver.get(search_url)
        
        # Esperar un poco más de tiempo para asegurarse de que la página cargue
        print("Esperando a que la página de resultados cargue...")
        time.sleep(10)
        
        wait = WebDriverWait(driver, 30)

        # 3. Esperar a que los resultados carguen
        try:
            # Intentar varios selectores posibles para los resultados
            selectors = [".search-result", ".items-results .issue-item", "#pb-page-content .issue-item"]
            results_found = False
            
            for selector in selectors:
                try:
                    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))
                    print(f"Resultados de búsqueda encontrados con selector: {selector}")
                    results_found = True
                    break
                except:
                    continue
                    
            if not results_found:
                print("No se pudieron detectar automáticamente los resultados de búsqueda.")
                print("Mostrando información de la página actual:")
                print(f"URL: {driver.current_url}")
                print(f"Título: {driver.title}")
                
                # Muestra un fragmento del HTML para diagnóstico
                html_snippet = driver.page_source[:500] + "..." if len(driver.page_source) > 500 else driver.page_source
                print(f"Fragmento HTML: {html_snippet}")
                
                # Preguntar al usuario si ve los resultados
                user_input = input("¿Puedes ver resultados de búsqueda en el navegador? (s/n): ")
                if user_input.lower() != 's':
                    print("Reintentando la búsqueda con enfoque manual...")
                    # Esperar que el usuario haga la búsqueda
                    input("Por favor, realiza la búsqueda manualmente en el navegador y presiona 'Enter' cuando estén visibles los resultados...")
                else:
                    print("Continuando con el proceso...")
        except Exception as e:
            print(f"Error al verificar resultados de búsqueda: {e}")
            print("Solicitando intervención manual...")
            input("Por favor, verifica si hay resultados y presiona 'Enter' para continuar...")

        # 4. Aceptar cookies si es necesario
        try:
            cookie_buttons = driver.find_elements(By.CSS_SELECTOR, ".cc-btn.cc-accept-all, .acceptCookies")
            if cookie_buttons:
                cookie_buttons[0].click()
                print("Cookies aceptadas.")
                time.sleep(2)
        except Exception:
            print("No se encontró el banner de cookies o ya fue aceptado.")

        # Verificar si hay resultados o si la página muestra "no results found"
        page_source_lower = driver.page_source.lower()
        if "no results found" in page_source_lower or "your search returned no results" in page_source_lower:
            print("ADVERTENCIA: La búsqueda no arrojó resultados.")
            print("Intenta con una consulta diferente o verifica el acceso a ACM Digital Library.")
            return

        # Alternativa de exportación directa si no funciona el método de selección
        try:
            # Verificar si hay un botón de exportación para todos los resultados
            export_all_buttons = driver.find_elements(By.CSS_SELECTOR, "button.export-search, .export-citation-button")
            if export_all_buttons:
                print("Se encontró botón para exportar todos los resultados. Intentando método directo...")
                export_all_buttons[0].click()
                time.sleep(2)
                
                # Buscar opciones de exportación a BibTeX
                bibtex_options = driver.find_elements(By.CSS_SELECTOR, "a[data-format='bibtex'], a.exportFormat-bibtex")
                if bibtex_options:
                    bibtex_options[0].click()
                    print("Formato BibTeX seleccionado.")
                    time.sleep(2)
                    
                    # Buscar botón de descarga
                    download_buttons = driver.find_elements(By.CSS_SELECTOR, 
                                                          "button.download-citation, button.publicationFormatDownloadAs")
                    if download_buttons:
                        download_buttons[0].click()
                        print("Descarga iniciada para todos los resultados. Esperando 15 segundos...")
                        time.sleep(15)  # Esperar a que se complete la descarga
                        print("Exportación directa completa.")
                        return
        except Exception as e:
            print(f"Error en método de exportación directa: {e}. Intentando método estándar...")
            
        # Método de selección estándar con los selectores específicos proporcionados
        page_count = 1
        while True:
            print(f"\nProcesando página {page_count} de ACM...")
            
            try:
                # Usar los selectores específicos proporcionados
                specific_select_all = "#skip-to-main-content > main > div.container > div > div.col-lg-9.col-md-9.col-sm-8.sticko__side-content > div > div.search__bottom.clearfix.sticky_checkboxes > div.search__bottom-left > div.search__bottom-left__options > div.item-results__checkbox > label"
                specific_export_button = "#skip-to-main-content > main > div.container > div > div.col-lg-9.col-md-9.col-sm-8.sticko__side-content > div > div.search__bottom.clearfix.sticky_checkboxes > div.search__bottom-left > div.search__bottom-left__options > div.item-results__buttons.visible > a.btn.light.export-citation"
                specific_download_button = "#selectedTab > div > div.pull-right > ul > li:nth-child(1) > a"
                
                # 1. Intentar con el selector específico de "Seleccionar todos"
                try:
                    select_all_element = driver.find_element(By.CSS_SELECTOR, specific_select_all)
                    print("Encontrado el botón 'Seleccionar todos' con el selector específico.")
                    driver.execute_script("arguments[0].click();", select_all_element)
                    print("Se seleccionaron todos los resultados de la página.")
                    time.sleep(3)
                except Exception as e:
                    print(f"No se pudo seleccionar con el selector específico: {e}")
                    # Continuar con los selectores alternativos existentes
                    # Intentar diferentes selectores para checkboxes y elementos seleccionables
                    checkbox_selectors = [
                        ".item__checkbox", 
                        "input[type='checkbox'][name='selectPage']",
                        "input[type='checkbox'][name='markall']",  # Añadido según tu HTML
                        ".checkbox--primary input[type='checkbox']",  # Añadido según tu HTML
                        ".item-results__checkbox input[type='checkbox']",  # Añadido según tu HTML
                        ".issue-item input[type='checkbox']",
                        ".checkboxes"
                    ]
                    
                    checkboxes = []
                    for selector in checkbox_selectors:
                        try:
                            found_elements = driver.find_elements(By.CSS_SELECTOR, selector)
                            if found_elements:
                                checkboxes = found_elements
                                print(f"Checkboxes encontrados con selector: {selector} ({len(checkboxes)} elementos)")
                                break
                        except:
                            continue
                
                # 2. Botón de exportación con el selector específico
                try:
                    export_button = driver.find_element(By.CSS_SELECTOR, specific_export_button)
                    print("Botón de exportar encontrado con selector específico.")
                    driver.execute_script("arguments[0].click();", export_button)
                    print("Botón de exportar presionado.")
                    time.sleep(3)
                except Exception as e:
                    print(f"No se pudo encontrar el botón de exportar con selector específico: {e}")
                    # Continuar con los selectores alternativos
                    export_button_found = False
                    export_selectors = [
                        "button.showExport", 
                        "a.export-citation", 
                        "a.btn.light.export-citation",  # Añadido según tu HTML
                        "button.bulk-citation",
                        ".item-results__buttons a.export-citation"  # Añadido según tu HTML
                    ]
                    
                    for selector in export_selectors:
                        try:
                            export_buttons = driver.find_elements(By.CSS_SELECTOR, selector)
                            if export_buttons:
                                driver.execute_script("arguments[0].click();", export_buttons[0])
                                print(f"Botón de exportar presionado con selector: {selector}")
                                export_button_found = True
                                time.sleep(3)
                                break
                        except:
                            continue
                
                # 3. Seleccionar formato BibTeX (código existente)
                try:
                    bibtex_selectors = [
                        "a.exportFormat[data-format='bibtex']", 
                        "a[href*='bibtex']", 
                        "label[for*='bibtex']"
                    ]
                    
                    bibtex_selected = False
                    for selector in bibtex_selectors:
                        try:
                            bibtex_options = driver.find_elements(By.CSS_SELECTOR, selector)
                            if bibtex_options:
                                bibtex_options[0].click()
                                print(f"Formato BibTeX seleccionado con selector: {selector}")
                                bibtex_selected = True
                                time.sleep(2)
                                break
                        except:
                            continue
                    
                    if not bibtex_selected:
                        # Buscar por texto
                        bibtex_elements = driver.find_elements(By.XPATH, "//a[contains(.,'BibTeX')]")
                        if bibtex_elements:
                            bibtex_elements[0].click()
                            print("Formato BibTeX seleccionado por texto.")
                            time.sleep(2)
                except Exception as e:
                    print(f"Error al seleccionar formato BibTeX: {e}")
                
                # 4. Botón de descarga con selector específico
                try:
                    download_button = driver.find_element(By.CSS_SELECTOR, specific_download_button)
                    print("Botón de descarga encontrado con selector específico.")
                    driver.execute_script("arguments[0].click();", download_button)
                    print(f"Descarga iniciada para la página {page_count}. Esperando 15 segundos...")
                    time.sleep(15)
                except Exception as e:
                    print(f"No se pudo encontrar el botón de descarga con selector específico: {e}")
                    # Continuar con los selectores alternativos
                    download_selectors = [
                        "button.publicationFormatDownloadAs",
                        "button.download-citation",
                        "button[data-test-id='download-citation']",
                        "a.download__btn",  # Añadido según tu HTML
                        "li a[title='Download citation']"  # Añadido según tu HTML
                    ]
                    
                    for selector in download_selectors:
                        try:
                            download_buttons = driver.find_elements(By.CSS_SELECTOR, selector)
                            if download_buttons:
                                download_buttons[0].click()
                                print(f"Descarga iniciada para la página {page_count} con selector alternativo.")
                                time.sleep(15)
                                break
                        except:
                            continue
                
                # Cerrar diálogos o modales abiertos
                try:
                    close_buttons = driver.find_elements(By.CSS_SELECTOR, 
                        "button.close-reveal-modal, button.close, button[aria-label='Close']")
                    if close_buttons:
                        close_buttons[0].click()
                        print("Diálogo cerrado.")
                        time.sleep(2)
                except:
                    pass
                
                # Intentar desmarcar elementos seleccionados para la siguiente página
                try:
                    uncheck_selectors = ["a.checkboxes__label--uncheckAll", "button.clear-selections"]
                    uncheck_found = False
                    
                    for selector in uncheck_selectors:
                        try:
                            uncheck_buttons = driver.find_elements(By.CSS_SELECTOR, selector)
                            if uncheck_buttons:
                                uncheck_buttons[0].click()
                                print("Selecciones desmarcadas.")
                                uncheck_found = True
                                time.sleep(2)
                                break
                        except:
                            continue
                        
                    if not uncheck_found and checkboxes:
                        print("Desmarcando individualmente...")
                        for checkbox in checkboxes:
                            try:
                                driver.execute_script("arguments[0].click();", checkbox)
                                time.sleep(0.1)
                            except:
                                pass
                except Exception as e:
                    print(f"Error al desmarcar selecciones: {e}")
                
                # Buscar botón para la siguiente página
                try:
                    next_selectors = [
                        "a.pagination__btn--next:not(.disabled)", 
                        "a[aria-label='Next Page']",
                        "a[title='Go to next page']"
                    ]
                    
                    next_button_found = False;
                    for selector in next_selectors:
                        try:
                            next_buttons = driver.find_elements(By.CSS_SELECTOR, selector)
                            if next_buttons and len(next_buttons[0].get_attribute('class').split()) < 3:  # Evitar botones deshabilitados
                                next_buttons[0].click()
                                page_count += 1
                                print("Navegando a la siguiente página...")
                                time.sleep(5)  # Esperar a que cargue la siguiente página
                                next_button_found = True
                                break
                        except:
                            continue
                    
                    if not next_button_found:
                        # Buscar por texto o aspecto
                        next_buttons = driver.find_elements(By.XPATH, 
                            "//a[contains(.,'Next') or contains(.,'»') or contains(@rel,'next')]")
                        if next_buttons:
                            # Verificar si está deshabilitado
                            if "disabled" not in next_buttons[0].get_attribute('class'):
                                next_buttons[0].click()
                                page_count += 1
                                print("Navegando a la siguiente página (encontrado por texto)...")
                                time.sleep(5)
                            else:
                                print("Botón siguiente está deshabilitado. Finalizando...")
                                break
                        else:
                            print("No se encontró botón para la siguiente página. Finalizando...")
                            break
                except Exception as e:
                    print(f"Error al buscar botón de siguiente página: {e}")
                    print("Asumiendo que es la última página. Finalizando...")
                    break
            
            except Exception as e:
                print(f"Error general al procesar la página {page_count} de ACM: {e}")
                user_retry = input("¿Deseas intentar intervenir manualmente? (s/n): ")
                if user_retry.lower() == 's':
                    print("Por favor, realiza manualmente lo siguiente:")
                    print("1. Selecciona los resultados que deseas exportar")
                    print("2. Exporta en formato BibTeX")
                    print("3. Descarga los resultados")
                    input("Cuando hayas terminado, presiona 'Enter' para continuar...")
                    page_count += 1
                else:
                    print("Finalizando el proceso de scraping de ACM.")
                    break
                
    except Exception as e:
        print(f"Ocurrió un error inesperado durante el scraping de ACM: {e}")
    finally:
        print("--- Scraping de ACM Digital Library finalizado. ---")
        try:
            driver.quit()
        except:
            print("El navegador ya está cerrado.")

def scrape_ieee(query: str, download_dir: str):
    """
    Busca en IEEE Xplore y descarga los resultados. Requiere login manual.
    NOTA: Los selectores de la página pueden cambiar y romper el script.
    """
    print(f"\n--- Iniciando scraping en IEEE Xplore para: '{query}' ---")
    print("Utilizando navegador con tecnología anti-detección para evitar problemas de captcha...")
    
    absolute_download_dir = os.path.abspath(download_dir)
    driver = setup_driver(absolute_download_dir)

    try:
        # 1. NAVEGACIÓN MANUAL PARA LOGIN
        # IMPORTANTE: Cambia esta URL por la que usas en el portal de tu biblioteca para acceder a IEEE.
        login_url = "https://ieeexplore-ieee-org.crai.referencistas.com/Xplore/home.jsp"
        driver.get(login_url)

        print("\n" + "="*60)
        print(" ACCIÓN REQUERIDA: Inicia sesión en IEEE Xplore")
        print("="*60)
        print("1. En la ventana del navegador, usa 'Institutional Sign In' o el método que corresponda.")
        print("2. Una vez que el acceso esté validado (verás el logo de tu institución),")
        input("   vuelve a esta terminal y presiona 'Enter' para continuar...")
        print("="*60 + "\n")

        print("Login detectado. Continuando con la automatización...")

        # 2. Realizar la búsqueda después del login
        # El formato de la URL de búsqueda de IEEE es un poco diferente
        search_url = f"https://ieeexplore.ieee.org/search/searchresult.jsp?newsearch=true&queryText={query.replace(' ', '%20')}"
        driver.get(search_url)
        
        # Esperar a que la página cargue completamente
        print("Esperando a que la página de resultados cargue...")
        time.sleep(10)
        
        wait = WebDriverWait(driver, 30)

        # 3. Verificar si los resultados se han cargado
        try:
            # Intentar varios selectores posibles para detectar resultados
            result_selectors = [
                "div.List-results-container", 
                "xpl-results-list", 
                ".article-list",
                ".Results-container"
            ]
            
            results_found = False
            for selector in result_selectors:
                try:
                    # Usar un timeout más corto para probar rápidamente cada selector
                    short_wait = WebDriverWait(driver, 5)
                    short_wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))
                    print(f"Resultados de búsqueda encontrados con selector: {selector}")
                    results_found = True
                    break
                except:
                    continue
            
            if not results_found:
                print("No se detectaron automáticamente los resultados de búsqueda.")
                print(f"URL actual: {driver.current_url}")
                print(f"Título de la página: {driver.title}")
                
                # Preguntar al usuario si ve resultados
                user_input = input("¿Puedes ver resultados de búsqueda en el navegador? (s/n): ")
                if user_input.lower() != 's':
                    print("Intentando recargar la página...")
                    driver.refresh()
                    time.sleep(10)
                else:
                    print("Continuando con el proceso...")
                    
        except Exception as e:
            print(f"Error al verificar resultados: {e}")

        page_count = 1
        while True:
            print(f"\nProcesando página {page_count} de IEEE...")
            
            try:
                # IEEE tiene un patrón diferente: primero debemos esperar a que los resultados carguen completamente
                # Intentar verificar que la página ha cargado completamente
                try:
                    # Esperar a que desaparezca el indicador de carga
                    loading_indicators = [
                        "div.loading-indicator", 
                        ".progress-bar-striped"
                    ]
                    
                    for indicator in loading_indicators:
                        try:
                            # Si está presente, esperar a que desaparezca (máximo 5 segundos)
                            WebDriverWait(driver, 5).until_not(
                                EC.presence_of_element_located((By.CSS_SELECTOR, indicator))
                            )
                        except:
                            # No hay problema si no se encuentra inicialmente
                            pass
                    
                    # Esperar un momento adicional para asegurar que todo se ha cargado
                    time.sleep(5)
                except Exception as e:
                    print(f"Nota: {e}")
                
                # Selectores específicos proporcionados para IEEE
                specific_select_all = "#xplMainContent > div.ng-SearchResults.row.g-0 > div.col > xpl-results-list > div.results-actions.hide-mobile > label > input"
                specific_export_button = "#xplMainContent > div.ng-Dashboard > div.col-12.action-bar.hide-mobile > ul > li.Menu-item.inline-flexed.export-filter.no-line-break.pe-3.myproject-export > xpl-export-search-results > button"
                specific_citations_tab = "#ngb-nav-0"
                specific_bibtex_radio = "#ngb-nav-0-panel > xpl-citation-download > form > div.row.g-0.px-3 > section:nth-child(1) > div > label:nth-child(2) > input"
                specific_citation_abstract_radio = "#ngb-nav-0-panel > xpl-citation-download > form > div.row.g-0.px-3 > section.col-12.pt-3 > div > label:nth-child(2) > input"
                specific_download_button = "#ngb-nav-0-panel > xpl-citation-download > form > div.modal-footer.pe-3 > button.stats-SearchResults_Citation_Download.xpl-btn-primary"
                specific_next_button = "#xplMainContent > div.ng-SearchResults.row.g-0 > div.col > xpl-paginator > div.pagination-bar.hide-mobile.text-base-md-lh > ul > li.next-page-set > button"
                
                # 1. Intentar con el selector específico de "Seleccionar todos"
                try:
                    print("Intentando seleccionar todos los resultados con selector específico...")
                    select_all_element = driver.find_element(By.CSS_SELECTOR, specific_select_all)
                    print("Checkbox 'Select All' encontrado con selector específico.")
                    driver.execute_script("arguments[0].click();", select_all_element)
                    print("Se seleccionaron todos los resultados de la página.")
                    time.sleep(3)
                except Exception as e:
                    print(f"No se pudo seleccionar con el selector específico: {e}")
                    print("Intentando con selectores alternativos...")
                    
                    # Selectores alternativos para "Select All"
                    select_all_selectors = [
                        "xpl-select-all-on-page input", 
                        ".results-actions-selectall-checkbox",
                        "div.select-all-container input",
                        ".List-results-top input[type='checkbox']",
                        "input.select-all-checkbox"
                    ]
                    
                    # Intento con selectores alternativos
                    checkboxes = []
                    for selector in select_all_selectors:
                        try:
                            found_elements = driver.find_elements(By.CSS_SELECTOR, selector)
                            if found_elements:
                                checkboxes = found_elements
                                print(f"Checkboxes encontrados con selector: {selector} ({len(checkboxes)} elementos)")
                                driver.execute_script("arguments[0].click();", checkboxes[0])
                                print("Se seleccionaron todos los resultados de la página.")
                                time.sleep(3)
                                break
                        except:
                            continue
                
                # 2. Buscar el botón de exportación con selector específico
                try:
                    print("Intentando presionar botón de exportación con selector específico...")
                    export_button = driver.find_element(By.CSS_SELECTOR, specific_export_button)
                    print("Botón de exportación encontrado con selector específico.")
                    driver.execute_script("arguments[0].click();", export_button)
                    print("Botón de exportación presionado.")
                    time.sleep(3)
                except Exception as e:
                    print(f"No se pudo encontrar el botón de exportación con selector específico: {e}")
                    print("Intentando con selectores alternativos...")
                    
                    # Selectores alternativos para el botón de exportación
                    export_button_found = False
                    export_selectors = [
                        "button.showExport", 
                        "a.export-citation", 
                        "a.btn.light.export-citation",  # Añadido según tu HTML
                        "button.bulk-citation",
                        ".item-results__buttons a.export-citation"  # Añadido según tu HTML
                    ]
                    
                    for selector in export_selectors:
                        try:
                            export_buttons = driver.find_elements(By.CSS_SELECTOR, selector)
                            if export_buttons:
                                driver.execute_script("arguments[0].click();", export_buttons[0])
                                print(f"Botón de exportar presionado con selector: {selector}")
                                export_button_found = True
                                time.sleep(3)
                                break
                        except:
                            continue
                
                # 3. Seleccionar la pestaña Citations con selector específico
                try:
                    print("Intentando seleccionar pestaña Citations con selector específico...")
                    citations_tab = driver.find_element(By.CSS_SELECTOR, specific_citations_tab)
                    print("Pestaña Citations encontrada con selector específico.")
                    driver.execute_script("arguments[0].click();", citations_tab)
                    print("Pestaña Citations seleccionada.")
                    time.sleep(2)
                except Exception as e:
                    print(f"No se pudo seleccionar la pestaña Citations con selector específico: {e}")
                    print("Intentando con selectores alternativos...")
                    
                    # Intentar con selectores XPATH alternativos para Citations
                    citation_selectors = [
                        "//xpl-export-modal//label[contains(., 'Citations')]",
                        "//div[contains(@class, 'export-type')]//label[contains(., 'Citation')]",
                        "//input[@value='citation']/..",
                        "//a[contains(@id, 'ngb-nav-') and contains(text(), 'Citations')]",
                        "//div[contains(@class, 'export-modal')]//label[contains(., 'Citation')]"
                    ]
                    
                    citation_found = False
                    for selector in citation_selectors:
                        try:
                            citation_elements = driver.find_elements(By.XPATH, selector)
                            if citation_elements:
                                driver.execute_script("arguments[0].click();", citation_elements[0])
                                print(f"Opción 'Citations' encontrada y clicada con selector alternativo: {selector}")
                                citation_found = True
                                time.sleep(2)
                                break
                        except:
                            continue
                
                # 4. Seleccionar formato BibTeX con selector específico
                try:
                    print("Intentando seleccionar formato BibTeX con selector específico...")
                    bibtex_radio = driver.find_element(By.CSS_SELECTOR, specific_bibtex_radio)
                    print("Radio button BibTeX encontrado con selector específico.")
                    driver.execute_script("arguments[0].click();", bibtex_radio)
                    print("Formato BibTeX seleccionado.")
                    time.sleep(2)
                except Exception as e:
                    print(f"No se pudo seleccionar el formato BibTeX con selector específico: {e}")
                    print("Intentando con selectores alternativos...")
                    
                    # Selectores alternativos para BibTeX
                    bibtex_selectors = [
                        "//xpl-export-modal//label[contains(., 'BibTeX')]",
                        "//div[contains(@class, 'citation-format')]//label[contains(., 'BibTeX')]",
                        "//input[@name='download-format']/..",
                        "//div[contains(@class, 'export-modal')]//label[contains(., 'BibTeX')]"
                    ]
                    
                    bibtex_found = False
                    for selector in bibtex_selectors:
                        try:
                            bibtex_elements = driver.find_elements(By.XPATH, selector)
                            if bibtex_elements:
                                driver.execute_script("arguments[0].click();", bibtex_elements[0])
                                print(f"Opción 'BibTeX' encontrada y clicada con selector alternativo: {selector}")
                                bibtex_found = True
                                time.sleep(2)
                                break
                        except:
                            continue
                
                # 4.5. Seleccionar la opción "Citation and Abstract" (nuevo paso)
                try:
                    print("Intentando seleccionar opción 'Citation and Abstract'...")
                    citation_abstract_radio = driver.find_element(By.CSS_SELECTOR, specific_citation_abstract_radio)
                    print("Radio button 'Citation and Abstract' encontrado con selector específico.")
                    driver.execute_script("arguments[0].click();", citation_abstract_radio)
                    print("Opción 'Citation and Abstract' seleccionada.")
                    time.sleep(2)
                except Exception as e:
                    print(f"No se pudo seleccionar la opción 'Citation and Abstract' con selector específico: {e}")
                    print("Intentando con selectores alternativos...")
                    
                    # Selectores alternativos para Citation and Abstract
                    citation_abstract_selectors = [
                        "//input[@name='citations-format']/..",
                        "//label[contains(., 'Citation & Abstract')]",
                        "//div[contains(@class, 'citation-format')]//label[contains(., 'Abstract')]",
                        "//div[contains(@class, 'export-modal')]//label[contains(., 'Abstract')]"
                    ]
                    
                    citation_abstract_found = False
                    for selector in citation_abstract_selectors:
                        try:
                            elements = driver.find_elements(By.XPATH, selector)
                            if elements:
                                driver.execute_script("arguments[0].click();", elements[0])
                                print(f"Opción 'Citation & Abstract' encontrada y clicada con selector alternativo: {selector}")
                                citation_abstract_found = True
                                time.sleep(2)
                                break
                        except:
                            continue
                
                # 5. Iniciar la descarga con selector específico
                try:
                    print("Intentando presionar botón de descarga con selector específico...")
                    download_button = driver.find_element(By.CSS_SELECTOR, specific_download_button)
                    print("Botón de descarga encontrado con selector específico.")
                    driver.execute_script("arguments[0].click();", download_button)
                    print(f"Descarga iniciada para la página {page_count}. Esperando 15 segundos...")
                    time.sleep(15)  # Esperar a que se complete la descarga
                except Exception as e:
                    print(f"No se pudo encontrar el botón de descarga con selector específico: {e}")
                    print("Intentando con selectores alternativos...")
                    
                    # Selectores alternativos para el botón de descarga
                    download_selectors = [
                        "button.publicationFormatDownloadAs",
                        "button.download-citation",
                        "button[data-test-id='download-citation']",
                        "a.download__btn",  # Añadido según tu HTML
                        "li a[title='Download citation']"  # Añadido según tu HTML
                    ]
                    
                    for selector in download_selectors:
                        try:
                            download_buttons = driver.find_elements(By.CSS_SELECTOR, selector)
                            if download_buttons:
                                download_buttons[0].click()
                                print(f"Descarga iniciada para la página {page_count} con selector alternativo.")
                                time.sleep(15)
                                break
                        except:
                            continue
                
                # Cerrar diálogos o modales abiertos
                try:
                    close_buttons = driver.find_elements(By.CSS_SELECTOR, 
                        "button.modal-close, button.close-button, button[aria-label='Close']")
                    if close_buttons:
                        driver.execute_script("arguments[0].click();", close_buttons[0])
                        print("Diálogo cerrado.")
                        time.sleep(2)
                except:
                    pass
                
                # Intentar ir a la siguiente página con el selector específico del botón Next
                try:
                    # Comprobar primero si hay más páginas
                    last_page_indicators = driver.find_elements(By.XPATH, 
                        "//div[contains(@class, 'pagination') and contains(., 'Page') and contains(., 'of')]")
                    
                    if last_page_indicators:
                        pagination_text = last_page_indicators[0].text
                        print(f"Información de paginación: {pagination_text}")
                        
                        # Tratar de extraer la página actual y total de páginas
                        import re
                        match = re.search(r'Page (\d+) of (\d+)', pagination_text)
                        if match:
                            current_page = int(match.group(1))
                            total_pages = int(match.group(2))
                            print(f"Estamos en la página {current_page} de {total_pages}.")
                            
                            # Si ya estamos en la última página, salir del bucle
                            if current_page >= total_pages:
                                print("Esta es la última página. Finalizando...")
                                break
                    
                    # Usar el selector específico para el botón Next
                    try:
                        print("Intentando navegar a la siguiente página con selector específico...")
                        next_button = driver.find_element(By.CSS_SELECTOR, specific_next_button)
                        print("Botón 'Next' encontrado con selector específico.")
                        driver.execute_script("arguments[0].click();", next_button)
                        print("Navegando a la siguiente página...")
                        page_count += 1
                        time.sleep(8)  # Esperar a que cargue la siguiente página
                    except Exception as e:
                        print(f"No se pudo encontrar el botón 'Next' con selector específico: {e}")
                        print("Intentando con selectores alternativos...")
                        
                        # Intentar varios selectores para el botón "Siguiente"
                        next_button_selectors = [
                            "a.next-btn:not(.disabled)",
                            ".pagination-next:not(.disabled)",
                            "[data-testid='pagination-next-bottom']:not([disabled])",
                            "a[aria-label='Next Page']:not(.disabled)",
                            "li.next-page-set button",
                            "button.stats-Pagination_Next_11",
                            "button[aria-label='Next 10 pages of search results']"
                        ]
                        
                        next_button_found = False
                        for selector in next_button_selectors:
                            try:
                                next_buttons = driver.find_elements(By.CSS_SELECTOR, selector)
                                if next_buttons:
                                    # Verificar si está habilitado
                                    class_attr = next_buttons[0].get_attribute("class") or ""
                                    if "disabled" not in class_attr:
                                        driver.execute_script("arguments[0].click();", next_buttons[0])
                                        print(f"Botón 'Siguiente' encontrado y clicado con selector: {selector}")
                                        next_button_found = True
                                        page_count += 1
                                        time.sleep(8)  # Esperar a que cargue la siguiente página
                                        break
                                    else:
                                        print("Botón 'Siguiente' está deshabilitado. Parece ser la última página.")
                                        return
                            except:
                                continue
                        
                        if not next_button_found:
                            # Buscar por texto o aspecto
                            next_text_buttons = driver.find_elements(By.XPATH, 
                                "//button[contains(., 'Next')] | //a[contains(., 'Next') or contains(., '»') or contains(., '→')]")
                            if next_text_buttons:
                                class_attr = next_text_buttons[0].get_attribute("class") or ""
                                if "disabled" not in class_attr:
                                    driver.execute_script("arguments[0].click();", next_text_buttons[0])
                                    print("Botón 'Next' encontrado por texto y clicado")
                                    page_count += 1
                                    time.sleep(8)  # Esperar a que cargue la siguiente página
                                else:
                                    print("Botón 'Next' está deshabilitado. Finalizando...")
                                    break
                            else:
                                print("No se encontró el botón para la siguiente página. Finalizando...")
                                break
                except TimeoutException:
                    print("Timeout al buscar el botón 'Next'. Asumiendo que es la última página.")
                    break
                except Exception as e:
                    print(f"Error al buscar el botón 'Next': {e}")
                    print("Finalizando el proceso de scraping de IEEE.")
                    break
                
            except Exception as e:
                print(f"Error al procesar la página {page_count} de IEEE: {e}.")
                
                # Preguntar si el usuario desea intentar manualmente
                user_input = input("¿Deseas intentar exportar manualmente esta página? (s/n): ")
                if user_input.lower() == 's':
                    print("Por favor, realiza manualmente lo siguiente:")
                    print("1. Selecciona los resultados")
                    print("2. Exporta en formato BibTeX")
                    print("3. Descarga los resultados")
                    input("Cuando hayas terminado, presiona 'Enter' para continuar...")
                    
                    # Preguntar si desea ir a la siguiente página
                    next_page = input("¿Ir a la siguiente página? (s/n): ")
                    if next_page.lower() == 's':
                        # Intentar ir a la siguiente página manualmente
                        try:
                            # Buscar un botón que contenga "Next"
                            next_buttons = driver.find_elements(By.XPATH, "//a[contains(., 'Next')]")
                            if next_buttons:
                                next_buttons[0].click()
                                page_count += 1
                                time.sleep(8)
                                print("Navegando a la siguiente página...")
                            else:
                                print("No se encontró el botón 'Siguiente'. Finalizando...")
                                break
                        except:
                            print("Error al navegar manualmente. Finalizando...")
                            break
                    else:
                        print("Finalizando el proceso de scraping de IEEE.")
                        break
                else:
                    print("Saltando a la siguiente página...")
                    try:
                        # Buscar un botón que contenga "Next"
                        next_buttons = driver.find_elements(By.XPATH, "//a[contains(., 'Next')]")
                        if next_buttons:
                            next_buttons[0].click()
                            page_count += 1
                            time.sleep(8)
                            print("Navegando a la siguiente página...")
                        else:
                            print("No se encontró el botón 'Siguiente'. Finalizando...")
                            break
                    except:
                        print("No se pudo avanzar a la siguiente página. Finalizando...")
                        break
                
    except KeyboardInterrupt:
        print("\nOperación interrumpida por el usuario.")
    except Exception as e:
        print(f"Ocurrió un error inesperado durante el scraping de IEEE: {e}")
    finally:
        print("--- Scraping de IEEE Xplore finalizado. ---")
        try:
            driver.quit()
        except:
            print("El navegador ya está cerrado.")