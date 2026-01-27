"""
Dashboard Module
================
Web-based dashboard for IDS monitoring and predictions.
"""

import os
import sys
import base64
import io

import dash
from dash import dcc, html, dash_table, Input, Output, State
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import torch
import joblib
import plotly.express as px
import plotly.graph_objs as go
from typing import Optional, Tuple, Dict
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MODELS_DIR, DashboardConfig
from src.models.architectures import SimpleLSTM

logger = logging.getLogger(__name__)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class IDSDashboard:
    """
    Interactive dashboard for IDS monitoring.
    
    Features:
        - CSV file upload for batch prediction
        - Real-time attack visualization
        - Model performance metrics
    """
    
    def __init__(self, config: Optional[DashboardConfig] = None):
        """
        Initialize the dashboard.
        
        Args:
            config: DashboardConfig with dashboard settings
        """
        self.config = config or DashboardConfig()
        self.model = None
        self.scaler = None
        self.feature_columns = None
        
        self._load_model()
        self._create_app()
    
    def _load_model(self):
        """Load the trained model and scaler."""
        try:
            # Load scaler
            scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                self.feature_columns = self.scaler.feature_names_in_
                logger.info(f"Loaded scaler with {len(self.feature_columns)} features")
            
            # Load LSTM model
            lstm_path = os.path.join(MODELS_DIR, "lstm_final.pth")
            if os.path.exists(lstm_path):
                n_features = len(self.feature_columns) if self.feature_columns is not None else 71
                self.model = SimpleLSTM(input_dim=n_features, hidden=64)
                self.model.load_state_dict(
                    torch.load(lstm_path, map_location=device, weights_only=True)
                )
                self.model.to(device)
                self.model.eval()
                logger.info(f"Loaded LSTM model on {device}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
    
    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on a DataFrame.
        
        Args:
            df: DataFrame with network flow features
            
        Returns:
            Tuple of (predictions, confidence scores)
        """
        exclude_cols = ['is_attack', 'Label', 'Label_encoded', 'source_file', 'Timestamp', 'timestamp']
        
        if self.feature_columns is not None:
            X = df[[c for c in self.feature_columns if c in df.columns]].copy()
            for col in self.feature_columns:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.feature_columns]
        else:
            X = df.select_dtypes(include=[np.number])
            X = X.drop(columns=[c for c in exclude_cols if c in X.columns], errors='ignore')
        
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = ((X - X.mean()) / (X.std() + 1e-8)).values
        
        if self.model is not None:
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_scaled).to(device)
                outputs = self.model(X_tensor)
                probs = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(probs, dim=1).cpu().numpy()
                confidence = probs[:, 1].cpu().numpy()
        else:
            # Fallback: random predictions for demo
            predictions = np.random.randint(0, 2, len(X))
            confidence = np.random.random(len(X))
        
        return predictions, confidence
    
    def _create_app(self):
        """Create the Dash application."""
        self.app = dash.Dash(
            __name__,
            external_stylesheets=[dbc.themes.DARKLY],
            title="IDS Dashboard"
        )
        
        self.app.layout = dbc.Container([
            # Header
            dbc.Row([
                dbc.Col([
                    html.H1("🔐 Network Intrusion Detection System", className="text-center my-4"),
                    html.P("Upload network traffic CSV files for attack detection", className="text-center text-muted")
                ])
            ]),
            
            # Upload Section
            dbc.Row([
                dbc.Col([
                    dcc.Upload(
                        id='upload-data',
                        children=html.Div([
                            '📁 Drag & Drop or ',
                            html.A('Select CSV File', className="text-primary")
                        ]),
                        style={
                            'width': '100%',
                            'height': '80px',
                            'lineHeight': '80px',
                            'borderWidth': '2px',
                            'borderStyle': 'dashed',
                            'borderRadius': '10px',
                            'textAlign': 'center',
                            'margin': '20px 0'
                        },
                        multiple=False
                    )
                ], width=12)
            ]),
            
            # Stats Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(id='total-flows', children="0", className="card-title text-center"),
                            html.P("Total Flows", className="text-center text-muted")
                        ])
                    ], color="primary", outline=True)
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(id='benign-count', children="0", className="card-title text-center text-success"),
                            html.P("Benign", className="text-center text-muted")
                        ])
                    ], color="success", outline=True)
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(id='attack-count', children="0", className="card-title text-center text-danger"),
                            html.P("Attacks", className="text-center text-muted")
                        ])
                    ], color="danger", outline=True)
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(id='attack-rate', children="0%", className="card-title text-center text-warning"),
                            html.P("Attack Rate", className="text-center text-muted")
                        ])
                    ], color="warning", outline=True)
                ], width=3)
            ], className="mb-4"),
            
            # Charts Row
            dbc.Row([
                dbc.Col([
                    dcc.Graph(id='pie-chart')
                ], width=6),
                dbc.Col([
                    dcc.Graph(id='confidence-hist')
                ], width=6)
            ]),
            
            # Results Table
            dbc.Row([
                dbc.Col([
                    html.H4("📋 Prediction Results", className="mt-4 mb-3"),
                    html.Div(id='results-table')
                ])
            ]),
            
            # Footer
            dbc.Row([
                dbc.Col([
                    html.Hr(),
                    html.P(
                        "IDS Project - Time Series Deep Learning",
                        className="text-center text-muted"
                    )
                ])
            ])
        ], fluid=True)
        
        self._setup_callbacks()
    
    def _setup_callbacks(self):
        """Setup Dash callbacks."""
        
        @self.app.callback(
            [
                Output('total-flows', 'children'),
                Output('benign-count', 'children'),
                Output('attack-count', 'children'),
                Output('attack-rate', 'children'),
                Output('pie-chart', 'figure'),
                Output('confidence-hist', 'figure'),
                Output('results-table', 'children')
            ],
            [Input('upload-data', 'contents')],
            [State('upload-data', 'filename')]
        )
        def update_dashboard(contents, filename):
            if contents is None:
                empty_pie = go.Figure()
                empty_pie.update_layout(
                    template="plotly_dark",
                    title="Upload a file to see results"
                )
                empty_hist = go.Figure()
                empty_hist.update_layout(
                    template="plotly_dark",
                    title="Confidence Distribution"
                )
                return "0", "0", "0", "0%", empty_pie, empty_hist, html.P("No data uploaded")
            
            # Parse uploaded file
            content_type, content_string = contents.split(',')
            decoded = base64.b64decode(content_string)
            
            try:
                df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
            except Exception as e:
                return "Error", "Error", "Error", "Error", go.Figure(), go.Figure(), html.P(f"Error: {e}")
            
            # Make predictions
            predictions, confidence = self.predict(df)
            
            df['Prediction'] = ['Attack' if p == 1 else 'Benign' for p in predictions]
            df['Confidence'] = confidence
            
            # Calculate stats
            total = len(df)
            attacks = int(predictions.sum())
            benign = total - attacks
            attack_rate = f"{(attacks/total*100):.1f}%"
            
            # Pie chart
            pie_fig = px.pie(
                values=[benign, attacks],
                names=['Benign', 'Attack'],
                color_discrete_sequence=['#28a745', '#dc3545'],
                title="Traffic Distribution"
            )
            pie_fig.update_layout(template="plotly_dark")
            
            # Histogram
            hist_fig = px.histogram(
                df, x='Confidence',
                color='Prediction',
                color_discrete_map={'Benign': '#28a745', 'Attack': '#dc3545'},
                title="Confidence Distribution"
            )
            hist_fig.update_layout(template="plotly_dark")
            
            # Results table
            display_cols = ['Prediction', 'Confidence']
            if 'Label' in df.columns:
                display_cols = ['Label'] + display_cols
            
            table = dash_table.DataTable(
                data=df[display_cols].head(100).to_dict('records'),
                columns=[{'name': c, 'id': c} for c in display_cols],
                style_header={'backgroundColor': '#343a40', 'color': 'white'},
                style_cell={'backgroundColor': '#212529', 'color': 'white'},
                page_size=20
            )
            
            return str(total), str(benign), str(attacks), attack_rate, pie_fig, hist_fig, table
    
    def run(self, debug: bool = None):
        """
        Run the dashboard server.
        
        Args:
            debug: Enable debug mode
        """
        debug = debug if debug is not None else self.config.debug
        logger.info(f"Starting dashboard at http://{self.config.host}:{self.config.port}")
        self.app.run(
            host=self.config.host,
            port=self.config.port,
            debug=debug
        )


def run_dashboard():
    """Convenience function to run the dashboard."""
    dashboard = IDSDashboard()
    dashboard.run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_dashboard()
