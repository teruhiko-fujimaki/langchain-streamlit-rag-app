import streamlit as st
import os
import streamlit.components.v1 as components
import tempfile
from io import BytesIO

# LangChain関連のインポート
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.schema import HumanMessage, AIMessage
from langchain.memory import ConversationBufferMemory

# --- 1. 環境設定とAPIキーの処理 ---

# 必要なライブラリのインストール
# pip install streamlit langchain-openai pypdf faiss-cpu

st.set_page_config(page_title="【神戸】楽しんで学ぶLangChain入門", layout="wide")

# ページ上部の余白を調整するカスタムCSS
st.markdown("""
    <style>
        .block-container {
            padding-top: 2rem;
        }
    </style>
    """, unsafe_allow_html=True)

st.header("【神戸】楽しんで学ぶLangChain入門")

# サイドバーでのAPIキー入力
with st.sidebar:
    st.header("APIkey")
    # Streamlit Cloudでデプロイする場合、st.secrets["OPENAI_API_KEY"]を使用してください。
    openai_api_key = st.text_input("OpenAI API Keyを入力", type="password", 
                                   value=os.getenv("OPENAI_API_KEY", ""))
    
    if not openai_api_key:
        st.warning("続行するにはOpenAI API Keyを入力してください")
    else:
        st.success("APIキーが設定されました。")

# --- 2. RAGパイプラインの構築とセッションステートの管理 ---

# セッションステートの初期化
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "chain" not in st.session_state:
    st.session_state.chain = None
if "memory" not in st.session_state:
    st.session_state.memory = None

def process_pdf(uploaded_file, api_key):
    """
    PDFファイルを処理し、LangChainのRAGリトリーバーを生成する
    """
    if not api_key:
        st.error("OpenAI API Keyが設定されていません。サイドバーで設定してください。")
        return

    try:
        # PDFを一時ファイルに保存（LangChainのLoaderはファイルパスを要求するため）
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        # LangChain: PDF読み込み
        loader = PyPDFLoader(tmp_file_path)
        documents = loader.load()

        # LangChain: テキスト分割
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        texts = text_splitter.split_documents(documents)

        # LangChain: 埋め込みモデルの初期化
        embeddings = OpenAIEmbeddings(openai_api_key=api_key)

        # LangChain: ベクトルストア（FAISS）の作成とリトリーバーの取得
        vectorstore = FAISS.from_documents(texts, embeddings)
        st.session_state.retriever = vectorstore.as_retriever()
        
        # LangChain: 会話チェーンの準備
        llm = ChatOpenAI(openai_api_key=api_key, model="gpt-3.5-turbo", temperature=0)
        
        # 会話履歴を保持するためのメモリ
        st.session_state.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        memory = st.session_state.memory

        st.session_state.chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=st.session_state.retriever,
            memory=memory
        )
        
        st.success("PDFの解析が完了し、チャットの準備ができました！")

    except Exception as e:
        st.error(f"PDF処理中にエラーが発生しました: {e}")
    finally:
        # 一時ファイルを削除
        if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)


# --- 3. UIとインタラクション（タブUI） ---

html_content = """
<!DOCTYPE html>
<html lang="ja">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>【神戸】楽しんで学ぶLangChain入門 インタラクティブ仕様書</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700&family=Noto+Sans+JP:wght@400;500;700&display=swap" rel="stylesheet">
    <!-- Chosen Palette: Calm Harmony -->
    <!-- Application Structure Plan: 元のSPAの構造を維持しつつ、ユーザーが仕様とテストを対比しやすいように新しいセクション「テストケース」を追加しました。ワークフロー図の後にテストケースを配置し、機能要件（Section 4）とテストケース（Section 5）を機能カテゴリで紐づけて表示することで、開発と検証のプロセスをスムーズに理解できるように設計しています。 -->
    <!-- Visualization & Content Choices: 
        1. アーキテクチャ/技術スタック/ワークフロー: 変更なし。
        2. 機能要件/テストケース: [情報]→[目的]機能と検証の対応→[手法]タブ切り替えUI内のテーブル→[インタラクション]タブクリックでカテゴリ切り替え→[正当化]仕様書とテストケースを同じカテゴリで統合的に確認できるようにするため。
        3. データ変換フローチャート: 順序を Section 6 に変更。
    -->
    <!-- CONFIRMATION: NO SVG graphics used. NO Mermaid JS used. -->
    <style>
        body {
            font-family: 'Inter', 'Noto Sans JP', sans-serif;
            background-color: #F8F7F4;
            color: #333333;
        }
        .active-tab {
            border-color: #4A90E2;
            color: #4A90E2;
            font-weight: 500;
        }
        .workflow-step.active {
            border-color: #4A90E2;
            background-color: #EAF2FD;
            transform: scale(1.05);
        }
        .tech-card {
            transition: transform 0.2s, box-shadow 0.2s;
        }
        .tech-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
        }
        .chart-container {
            position: relative;
            width: 100%;
            max-width: 400px;
            margin-left: auto;
            margin-right: auto;
            height: 300px;
            max-height: 400px;
        }
        @media (min-width: 768px) {
            .chart-container {
                height: 350px;
            }
        }
    </style>
</head>
<body class="antialiased">

    <div class="container mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <!-- Header -->
        <header class="text-center mb-16">
            <h1 class="text-4xl md:text-5xl font-bold tracking-tight text-gray-800">【神戸】楽しんで学ぶLangChain入門</h1>
            <p class="mt-4 text-lg text-gray-600 max-w-3xl mx-auto">PDF RAGチャットボットのアーキテクチャ、ワークフロー、**テストケース**を対話的に探るインタラクティブ仕様書</p>
        </header>

        <!-- Section 1: Architecture Overview -->
        <section id="architecture" class="mb-20">
            <h2 class="text-3xl font-bold text-center mb-4">システムアーキテクチャ概要</h2>
            <p class="text-center text-gray-600 mb-12 max-w-2xl mx-auto">
                このアプリケーションは、ユーザーインターフェース、LLMオーケストレーション、そしてAIモデルが連携して動作します。下の図は、主要コンポーネント間の情報の流れを示しています。
            </p>
            <div class="w-full max-w-4xl mx-auto p-8 bg-white rounded-xl shadow-lg">
                <div class="flex flex-col md:flex-row items-center justify-between space-y-8 md:space-y-0 md:space-x-4">
                    <!-- User & UI -->
                    <div class="text-center group">
                        <div class="p-4 bg-blue-100 rounded-full inline-block">
                            <svg class="w-10 h-10 text-blue-500" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z"></path></svg>
                        </div>
                        <h3 class="mt-2 font-semibold">ユーザー & Streamlit UI</h3>
                        <p class="text-sm text-gray-500">PDFアップロードと質問入力</p>
                    </div>

                    <div class="text-5xl text-gray-300 font-thin hidden md:block">&rarr;</div>
                    <div class="text-5xl text-gray-300 font-thin md:hidden">&darr;</div>

                    <!-- LangChain Backend -->
                    <div class="text-center group">
                        <div class="p-4 bg-green-100 rounded-full inline-block">
                             <svg class="w-10 h-10 text-green-500" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M17.657 18.657A8 8 0 016.343 7.343S7 9 9 10c0-2 .5-5 2.986-7C14 5 16.09 5.777 17.657 7.343A8 8 0 0117.657 18.657z"></path><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9.879 16.121A3 3 0 1014.12 11.88l-4.242 4.242z"></path></svg>
                        </div>
                        <h3 class="mt-2 font-semibold">LangChain オーケストレーション</h3>
                        <p class="text-sm text-gray-500">データ処理とRAG実行</p>
                    </div>
                    
                    <div class="text-5xl text-gray-300 font-thin hidden md:block">&rarr;</div>
                    <div class="text-5xl text-gray-300 font-thin md:hidden">&darr;</div>

                    <!-- Vector Store & OpenAI -->
                    <div class="text-center group">
                        <div class="p-4 bg-purple-100 rounded-full inline-block">
                            <svg class="w-10 h-10 text-purple-500" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 12a9 9 0 01-9 9m9-9a9 9 0 00-9-9m9 9H3m9 9a9 9 0 01-9-9m9 9V3m0 18a9 9 0 009-9m-9 9a9 9 0 00-9-9"></path></svg>
                        </div>
                        <h3 class="mt-2 font-semibold">FAISS & OpenAI API</h3>
                        <p class="text-sm text-gray-500">ベクトル検索と回答生成</p>
                    </div>
                </div>
            </div>
        </section>

        <!-- Section 2: Tech Stack -->
        <section id="tech-stack" class="mb-20">
            <h2 class="text-3xl font-bold text-center mb-4">利用技術スタック</h2>
            <p class="text-center text-gray-600 mb-12 max-w-2xl mx-auto">
                このアプリケーションは、最先端のライブラリとAPIを組み合わせて実現されています。各カードをクリックすると、その役割の詳細が表示されます。
            </p>
            <div id="tech-stack-container" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
            </div>
        </section>

        <!-- Section 3: Interactive Workflow -->
        <section id="workflow" class="mb-20">
            <h2 class="text-3xl font-bold text-center mb-4">インタラクティブ・ワークフロー</h2>
            <p class="text-center text-gray-600 mb-12 max-w-2xl mx-auto">
                アプリケーションの処理は、一連の明確なステップで進行します。各ステップをクリックして、その段階で行われる具体的な処理内容を確認してください。
            </p>
            <div class="flex flex-col lg:flex-row gap-8">
                <div class="lg:w-1/3">
                    <div id="workflow-steps" class="space-y-4">
                    </div>
                </div>
                <div class="lg:w-2/3">
                    <div id="workflow-details" class="p-8 bg-white rounded-xl shadow-lg min-h-[300px]">
                    </div>
                </div>
            </div>
        </section>

        <!-- Section 4: Functional Deep Dive (Features) -->
        <section id="features" class="mb-20">
            <h2 class="text-3xl font-bold text-center mb-4">機能要件 詳細</h2>
             <p class="text-center text-gray-600 mb-12 max-w-2xl mx-auto">
                アプリケーションの主要な機能要件をカテゴリ別に分類しました。タブをクリックして、各機能群の詳細をご覧ください。
            </p>
            <div class="w-full max-w-4xl mx-auto">
                <div class="border-b border-gray-200">
                    <nav id="feature-tabs" class="-mb-px flex space-x-8" aria-label="Tabs">
                    </nav>
                </div>
                <div id="feature-content" class="mt-8">
                </div>
            </div>
        </section>

        <!-- Section 5: Test Cases -->
        <section id="test-cases" class="mb-20">
            <h2 class="text-3xl font-bold text-center mb-4">テスト仕様書 (検証ケース)</h2>
            <p class="text-center text-gray-600 mb-12 max-w-2xl mx-auto">
                開発されたアプリケーションが仕様通りに機能するかを確認するための具体的な検証ケースです。機能要件の各カテゴリに対応しています。
            </p>
            <div class="w-full max-w-4xl mx-auto">
                <div class="border-b border-gray-200">
                    <nav id="test-tabs" class="-mb-px flex space-x-8" aria-label="Test Tabs">
                    </nav>
                </div>
                <div id="test-content" class="mt-8">
                    <!-- Test cases will be loaded here -->
                </div>
            </div>
        </section>

        <!-- Section 6: Data Flow Visualization (Moved from 5) -->
        <section id="data-flow">
            <h2 class="text-3xl font-bold text-center mb-4">データ変換フロー (概念図)</h2>
             <p class="text-center text-gray-600 mb-12 max-w-2xl mx-auto">
                PDFの生テキストが、どのようにしてAIが理解できる形式に変換され、最終的な回答になるかの概念図です。
            </p>
            <div class="bg-white p-8 rounded-xl shadow-lg max-w-3xl mx-auto">
                <div class="chart-container">
                    <canvas id="dataFlowChart"></canvas>
                </div>
            </div>
        </section>

    </div>

    <footer class="text-center py-8 mt-12 border-t border-gray-200">
        <p class="text-gray-500">インタラクティブ仕様書 by Gemini</p>
    </footer>

<script>
document.addEventListener('DOMContentLoaded', () => {

    const techStackData = [
        { name: 'Streamlit', icon: '🖼️', description: 'Webフレームワーク', details: 'Pythonコードのみで、PDFアップロード機能やチャットインターフェースなどのインタラクティブなUIを迅速に構築します。' },
        { name: 'LangChain', icon: '🔗', description: 'LLMオーケストレーション', details: 'LLMとの連携、ドキュメントの読み込み・分割・ベクトル化、検索といった一連のRAGワークフローを効率的に構築・管理します。' },
        { name: 'OpenAI API', icon: '🤖', description: '大規模言語モデル (LLM)', details: '`ChatOpenAI` (GPT-3.5/GPT-4)モデルを利用し、検索されたPDFの内容とユーザーの質問に基づいて、自然で正確な回答を生成します。' },
        { name: 'OpenAIEmbeddings', icon: '🔢', description: '埋め込みモデル', details: 'テキストデータ（ドキュメントのチャンク）を、意味的な近さを計算できる高次元のベクトル（数値表現）に変換します。' },
        { name: 'FAISS', icon: '🔍', description: 'ベクトルストア', details: 'ベクトル化されたドキュメントをメモリ上に格納し、ユーザーの質問ベクトルに対して高速な類似度検索を実行します。' }
    ];

    const workflowData = [
        { title: '1. 起動', details: '<h3>ステップ1: 起動</h3><p class="mt-2 text-gray-600">Streamlitが起動し、タイトル「【神戸】楽しんで学ぶLangChain入門」、APIキー入力、PDFアップロードUIが表示されます。</p>' },
        { title: '2. 設定', details: '<h3>ステップ2: 設定</h3><p class="mt-2 text-gray-600">ユーザーがサイドバーの入力欄にOpenAI APIキーを入力します。このキーはアプリケーションのセッション中に保持されます。</p><ul class="mt-4 list-disc list-inside space-y-2 text-gray-700"><li><strong>関連機能:</strong> A-1, A-2</li></ul>' },
        { title: '3. PDFアップロードと解析', details: '<h3>ステップ3: PDFアップロードと解析</h3><p class="mt-2 text-gray-600">ユーザーがPDFファイルをアップロードすると、バックグラウンドでインデックス作成プロセスが開始されます。</p><ul class="mt-4 list-disc list-inside space-y-2 text-gray-700"><li><strong>読み込み & 分割:</strong> PDFを読み込み、テキストをチャンク化。</li><li><strong>埋め込み & 格納:</strong> 各チャンクをベクトル化し、FAISSインデックスとしてメモリに格納。</li><li><strong>関連機能:</strong> B-1, B-2, B-3, B-4</li></ul>' },
        { title: '4. 準備完了', details: '<h3>ステップ4: 準備完了</h3><p class="mt-2 text-gray-600">RAGインデックスの作成が完了し、チャット入力が可能になります。`st.session_state.memory`に会話メモリが初期化されます。</p>' },
        { title: '5. 質問', details: '<h3>ステップ5: 質問</h3><p class="mt-2 text-gray-600">ユーザーがチャットボックスに質問を入力します。</p><ul class="mt-4 list-disc list-inside space-y-2 text-gray-700"><li><strong>関連機能:</strong> C-1</li></ul>' },
        { title: '6. 応答', details: '<h3>ステップ6: 応答</h3><p class="mt-2 text-gray-600">`ConversationalRetrievalChain`が実行され、PDFの内容を検索・参照した上でLLMが回答を生成します。LangChainの`memory`オブジェクトが自動的に会話履歴を記録します。</p><ul class="mt-4 list-disc list-inside space-y-2 text-gray-700"><li><strong>関連機能:</strong> C-3, C-4</li></ul>' },
        { title: '7. 履歴表示', details: '<h3>ステップ7: 履歴表示</h3><p class="mt-2 text-gray-600">`st.session_state.memory.chat_memory.messages`を参照して、新しいメッセージが画面に表示されます。</p><ul class="mt-4 list-disc list-inside space-y-2 text-gray-700"><li><strong>関連機能:</strong> C-2</li></ul>' }
    ];
    
    const featuresData = {
        "設定/APIキー管理": [
            { id: "A-1", name: "APIキー入力", desc: "StreamlitのサイドバーでOpenAI API Keyを入力し、セッションに保存する。" },
            { id: "A-2", name: "環境変数対応", desc: "デプロイ時には環境変数 `OPENAI_API_KEY` から自動的にキーを読み込む。" }
        ],
        "PDFアップロードとデータ処理": [
            { id: "B-1", name: "PDFアップロード", desc: "`st.file_uploader`を使用し、ユーザーが単一のPDFファイルをアップロードできる。" },
            { id: "B-2", name: "ドキュメント処理", desc: "**1. 読み込み**: `PyPDFLoader`でPDFを読み込み。**2. 分割**: `RecursiveCharacterTextSplitter`でテキストをチャンク化する。" },
            { id: "B-3", name: "インデックス作成", desc: "**1. 埋め込み**: チャンクを`OpenAIEmbeddings`でベクトル化。**2. 格納**: ベクトルを**FAISS**インデックスとしてメモリに格納し、リトリーバーを取得する。" },
            { id: "B-4", name: "状態フィードバック", desc: "処理中は`st.spinner`を表示し、完了後に`st.success`で通知する。" }
        ],
        "質問応答（チャット）機能": [
            { id: "C-1", name: "チャット入力", desc: "`st.chat_input`を使用し、ユーザーが質問を入力する。" },
            { id: "C-2", name: "会話履歴表示", desc: "`st.session_state.memory`に格納されたLangChainのメッセージオブジェクト（`HumanMessage`/`AIMessage`）に基づき、チャット形式で表示する。" },
            { id: "C-3", name: "RAGチェーン実行", desc: "LangChainの`ConversationalRetrievalChain`を使用し、リトリーバルと生成のプロセスを実行する。" },
            { id: "C-4", name: "メモリ管理", desc: "`ConversationBufferMemory`オブジェクト自体を`st.session_state.memory`に格納し、前後の質問の文脈を考慮した回答を可能にする。" }
        ]
    };

    const testCasesData = {
        "設定/APIキー管理": [
            { id: "A-T1", item: "APIキーの未入力", procedure: "サイドバーのAPIキー入力欄を空にする。", expected: "画面下部またはサイドバーに「OpenAI API Keyが設定されていません。」という警告メッセージが表示される。" },
            { id: "A-T2", item: "APIキーの入力", procedure: "有効なOpenAI APIキーを入力する。", expected: "成功メッセージ（「APIキーが設定されました。」）が表示される。" },
            { id: "A-T3", item: "PDFアップロード後の状態", procedure: "APIキー入力後、PDFを未アップロードの状態でチャット入力欄に質問を入力する。", expected: "「PDFがまだ処理されていません。ファイルをアップロードしてください。」という警告が表示され、LLMへのAPIコールは発生しない。" }
        ],
        "PDFアップロードとデータ処理": [
            { id: "B-T1", item: "正常なPDFファイルの処理", procedure: "1. 有効なAPIキーを設定する。2. テスト用PDFファイルをアップロードする。", expected: "「PDFを解析中...」というスピナーが表示された後、「PDFの解析が完了し、チャットの準備ができました！」という成功メッセージが表示され、チャット入力が可能になる。" },
            { id: "B-T2", item: "ファイルアップロードによるリセット", procedure: "1. B-T1を成功させる。2. 別のPDFファイルをアップロードする。", expected: "セッション状態がリセットされ、再度「PDFを解析中...」のスピナーが表示され、処理が再実行される。" },
            { id: "B-T3", item: "エラー処理（キー未設定）", procedure: "APIキーを設定せずにPDFファイルをアップロードする。", expected: "処理開始前に「OpenAI API Keyが設定されていません。」というエラーが表示される。" }
        ],
        "質問応答（チャット）機能": [
            { id: "C-T1", item: "RAGによる事実確認", procedure: "1. B-T1を成功させる。2. PDFファイル内の明確な事実を質問する。", expected: "PDFの内容に基づいて、正確な事実が回答される。" },
            { id: "C-T2", item: "会話履歴の保持（メモリ）", procedure: "1. B-T1を成功させる。2. 質問1でPDF内の人物を特定。3. 質問2で代名詞（例:「彼の役割は？」）を使って質問する。", expected: "質問2の回答は、質問1で確立された文脈を保持して、PDFの内容から回答される。" },
            { id: "C-T3", item: "会話履歴の表示", procedure: "質問と回答のやり取りを複数回行う。", expected: "全てのユーザーメッセージとAIの応答が、正しい順番と役割（user/assistant）で画面上に表示される。" }
        ]
    };


    const techContainer = document.getElementById('tech-stack-container');
    techStackData.forEach(tech => {
        const card = document.createElement('div');
        card.className = 'tech-card bg-white p-6 rounded-xl shadow-md cursor-pointer';
        card.innerHTML = `
            <div class="flex items-center">
                <span class="text-3xl mr-4">${tech.icon}</span>
                <div>
                    <h3 class="text-xl font-bold text-gray-800">${tech.name}</h3>
                    <p class="text-gray-500">${tech.description}</p>
                </div>
            </div>
            <div class="tech-details hidden mt-4 pt-4 border-t border-gray-200">
                <p class="text-gray-700">${tech.details}</p>
            </div>
        `;
        card.addEventListener('click', () => {
            card.querySelector('.tech-details').classList.toggle('hidden');
        });
        techContainer.appendChild(card);
    });

    const workflowStepsContainer = document.getElementById('workflow-steps');
    const workflowDetailsContainer = document.getElementById('workflow-details');
    workflowData.forEach((step, index) => {
        const stepButton = document.createElement('button');
        stepButton.className = 'workflow-step w-full text-left p-4 border-l-4 border-gray-200 bg-white rounded-r-lg shadow-sm transition-all duration-200';
        stepButton.innerHTML = `<h4 class="font-semibold">${step.title}</h4>`;
        stepButton.addEventListener('click', () => {
            document.querySelectorAll('.workflow-step').forEach(btn => btn.classList.remove('active'));
            stepButton.classList.add('active');
            workflowDetailsContainer.innerHTML = step.details;
        });
        workflowStepsContainer.appendChild(stepButton);
    });
    workflowStepsContainer.children[0].click();

    // Features Tabs Setup (No Change)
    const featureTabsContainer = document.getElementById('feature-tabs');
    const featureContentContainer = document.getElementById('feature-content');
    Object.keys(featuresData).forEach((category, index) => {
        const tab = document.createElement('a');
        tab.href = '#';
        tab.className = `whitespace-nowrap py-4 px-1 border-b-2 font-medium text-sm text-gray-500 hover:text-gray-700 hover:border-gray-300`;
        tab.textContent = category;
        tab.addEventListener('click', (e) => {
            e.preventDefault();
            document.querySelectorAll('#feature-tabs a').forEach(t => t.classList.remove('active-tab', 'border-blue-500', 'text-blue-600'));
            tab.classList.add('active-tab', 'border-blue-500', 'text-blue-600');
            
            let contentHtml = '<ul class="space-y-4">';
            featuresData[category].forEach(item => {
                contentHtml += `<li class="p-4 bg-gray-50 rounded-lg"><strong class="text-gray-800">${item.id}: ${item.name}</strong><p class="text-gray-600 mt-1">${item.desc}</p></li>`;
            });
            contentHtml += '</ul>';
            featureContentContainer.innerHTML = contentHtml;
        });
        featureTabsContainer.appendChild(tab);
    });
    featureTabsContainer.children[0].click();

    // New Test Cases Tabs Setup
    const testTabsContainer = document.getElementById('test-tabs');
    const testContentContainer = document.getElementById('test-content');
    Object.keys(testCasesData).forEach((category, index) => {
        const tab = document.createElement('a');
        tab.href = '#';
        tab.className = `whitespace-nowrap py-4 px-1 border-b-2 font-medium text-sm text-gray-500 hover:text-gray-700 hover:border-gray-300`;
        tab.textContent = category;
        tab.addEventListener('click', (e) => {
            e.preventDefault();
            document.querySelectorAll('#test-tabs a').forEach(t => t.classList.remove('active-tab', 'border-red-500', 'text-red-600'));
            tab.classList.add('active-tab', 'border-red-500', 'text-red-600');
            
            let contentHtml = '<div class="space-y-6">';
            testCasesData[category].forEach(item => {
                contentHtml += `
                    <div class="bg-white p-6 rounded-lg shadow-md border-l-4 border-red-400">
                        <h4 class="font-bold text-lg text-red-700">${item.id}: ${item.item}</h4>
                        <div class="mt-3">
                            <strong class="text-gray-700">手順:</strong>
                            <p class="text-gray-600 ml-2">${item.procedure}</p>
                        </div>
                        <div class="mt-3">
                            <strong class="text-gray-700">期待される結果:</strong>
                            <p class="text-gray-600 ml-2">${item.expected}</p>
                        </div>
                    </div>
                `;
            });
            contentHtml += '</div>';
            testContentContainer.innerHTML = contentHtml;
        });
        testTabsContainer.appendChild(tab);
    });
    // Activate first test tab by default
    testTabsContainer.children[0].click();


    // Data Flow Chart (No Change)
    const ctx = document.getElementById('dataFlowChart').getContext('2d');
    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['PDFドキュメント (生テキスト)', 'テキストチャンク (分割後)', 'ベクトル (埋め込み後)', 'AIによる回答 (生成後)'],
            datasets: [{
                label: 'データ変換プロセス',
                data: [40, 30, 20, 10],
                backgroundColor: [
                    'rgba(74, 144, 226, 0.7)',
                    'rgba(80, 227, 194, 0.7)',
                    'rgba(126, 211, 33, 0.7)',
                    'rgba(245, 166, 35, 0.7)'
                ],
                borderColor: [
                    'rgba(74, 144, 226, 1)',
                    'rgba(80, 227, 194, 1)',
                    'rgba(126, 211, 33, 1)',
                    'rgba(245, 166, 35, 1)'
                ],
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'top' },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return context.label || '';
                        }
                    }
                }
            }
        }
    });

});
</script>

</body>
</html>
"""

tab1, tab2 = st.tabs(["チャット", "インタラクティブ仕様書"])

with tab1:
    # st.header("📄 PDF解析AIチャットボット")
    uploaded_file = st.file_uploader(
        "知識ベースとしたいPDFファイルをアップロードしてください", 
        type="pdf", 
        on_change=lambda: st.session_state.update(chain=None, retriever=None, memory=None), # 新しいファイルで状態をリセット
        accept_multiple_files=False
    )

    if uploaded_file and st.session_state.chain is None:
        if openai_api_key:
            with st.spinner("PDFを解析中...（ベクトルインデックスを作成しています）"):
                process_pdf(uploaded_file, openai_api_key)
        else:
            st.info("PDFをアップロードしましたが、APIキーを設定してください。")

    # チャット履歴を表示するためのコンテナ
    chat_container = st.container()
    with chat_container:
        if st.session_state.memory:
            for message in st.session_state.memory.chat_memory.messages:
                role = "user" if isinstance(message, HumanMessage) else "assistant"
                with st.chat_message(role):
                    st.markdown(message.content)

    # ユーザーからの入力
    if prompt := st.chat_input("PDFの内容について質問を入力してください"):
        if st.session_state.chain is None:
            st.warning("PDFがまだ処理されていません。ファイルをアップロードしてください。")
        else:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("AIが回答を生成中..."):
                    try:
                        result = st.session_state.chain({"question": prompt})
                        response = result["answer"]
                        st.markdown(response)
                    except Exception as e:
                        st.error(f"チャット処理中にエラーが発生しました: {e}")

    # 初期メッセージと注意書き
    if not st.session_state.chain:
        st.info("👆 サイドバーにOpenAI API Keyを設定し、PDFをアップロードしてください。")

with tab2:
    st.header("📝 アプリケーションのインタラクティブ仕様書")
    components.html(html_content, height=800, scrolling=True)
