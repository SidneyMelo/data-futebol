import json
import uuid  # Importado para a técnica de "cache busting"
import os
from flask import Flask, render_template, request, flash, redirect, url_for, session, jsonify
from flask_session import Session

# Utilitário: pretty-print de JSON para exibição nos templates

def prettyjson(value):
    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except Exception:
        # Se algo der errado, retorna a string bruta
        return str(value)

# --- 1. Inicialização e Configuração ---

# Cria a instância da aplicação Flask
app = Flask(__name__)

# Chave de sessão/flash (lê de env ou gera uma de desenvolvimento)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-" + uuid.uuid4().hex)

# Limite opcional de upload (ex.: 16 MB)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_CONTENT_LENGTH", 16 * 1024 * 1024))

# Configura a sessão para ser do tipo "filesystem" (armazenada em arquivos no servidor)
# Isso resolve o problema de cookies grandes para arquivos JSON volumosos.
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "filesystem"

# Inicializa o objeto de Sessão com a nossa aplicação
Session(app)

# registra filtro para usar em templates: {{ data|prettyjson }}
app.jinja_env.filters["prettyjson"] = prettyjson


# --- 2. Definição das Rotas (Views) ---

@app.route('/')
def index():
    """
    Renderiza a página inicial (index.html), que contém o formulário de upload.
    """
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """
    Rota que lida com o upload do arquivo (método POST).
    Ela processa o arquivo, salva os dados na sessão e redireciona para a página de visualização.
    """
    # Verifica se um arquivo foi realmente enviado no formulário
    if 'json_file' not in request.files or request.files['json_file'].filename == '':
        flash('Nenhum arquivo selecionado. Por favor, escolha um arquivo .json.')
        return redirect(url_for('index'))

    file = request.files['json_file']

    # Verifica se o arquivo tem a extensão .json
    if file and (file.filename.lower().endswith('.json') or file.mimetype in {"application/json", "text/json", "application/octet-stream"}):
        try:
            # Lê o conteúdo do arquivo e decodifica para string UTF-8
            content = file.stream.read().decode("utf-8")
            # Converte a string JSON para um objeto Python (dicionário ou lista)
            data = json.loads(content)
            
            # Normaliza tipos simples (ex.: numero/strings soltas) para visualização consistente
            if not isinstance(data, (dict, list)):
                data = {"_value": data}
            
            # Armazena os dados processados na sessão do servidor
            session['json_data'] = data
            
            # Redireciona o usuário para a rota de visualização (/viewer)
            return redirect(url_for('view_json'))

        except json.JSONDecodeError:
            flash('Erro: O arquivo enviado não contém um JSON válido.')
            return redirect(url_for('index'))
        except Exception as e:
            flash(f'Ocorreu um erro inesperado ao processar o arquivo: {e}')
            return redirect(url_for('index'))
    else:
        flash('Formato de arquivo inválido. Por favor, envie um arquivo com a extensão .json')
        return redirect(url_for('index'))


@app.route('/api/data', methods=['GET'])
def api_data():
    """Retorna o JSON atualmente em sessão como resposta JSON."""
    data = session.get('json_data')
    if data is None:
        return jsonify({"error": "Nenhum JSON carregado"}), 404
    return jsonify(data)

@app.route('/clear', methods=['POST', 'GET'])
def clear_session():
    """Limpa dados da sessão e volta para a página inicial."""
    session.pop('json_data', None)
    flash('Sessão limpa. Envie um novo arquivo JSON.')
    return redirect(url_for('index'))

@app.route('/viewer')
def view_json():
    """
    Rota que exibe os dados do JSON (método GET).
    Ela recupera os dados da sessão e os envia para o template de visualização.
    """
    # Pega os dados que foram armazenados na sessão pela rota /upload
    data = session.get('json_data', None)

    # Se não houver dados na sessão, redireciona para a página inicial com um aviso
    if not data:
        flash('Para visualizar, primeiro envie um arquivo JSON.')
        return redirect(url_for('index'))
        
    # Metadados simples para ajudar na renderização
    is_dict = isinstance(data, dict)
    is_list = isinstance(data, list)
        
    # Gera um ID único para forçar o recarregamento dos arquivos estáticos (CSS/JS)
    cache_buster = uuid.uuid4()
    
    # Renderiza o template viewer.html, passando os dados e o cache_buster
    return render_template(
        'viewer.html',
        data=data,
        cache_buster=cache_buster,
        is_dict=is_dict,
        is_list=is_list,
    )


# --- 3. Execução da Aplicação ---

if __name__ == '__main__':
    # Inicia o servidor de desenvolvimento do Flask
    # debug=True: ativa o modo de depuração para facilitar o desenvolvimento
    # port=5001: usa a porta 5001 para evitar conflitos com outros serviços
    app.run(debug=True, host='0.0.0.0', port=5001)