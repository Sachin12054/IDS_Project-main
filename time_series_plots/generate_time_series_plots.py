"""
================================================================================
TIME SERIES EXPLORATORY VISUALIZATION AND STATISTICAL ANALYSIS
================================================================================
Professional Time Series Analysis for IDS Network Traffic Data

Plots Generated:
1. Time Series Overview - Daily attack trends
2. Daily Seasonal Pattern - 24-hour repeating cycle
3. Weekly Pattern - Day-of-week analysis
4. Peak Hours Analysis - High attack periods
5. Decomposition - Trend + Seasonal + Residual
6. Stationarity Tests - ADF and KPSS
7. ACF/PACF Analysis - Autocorrelation
8. Attack Burst Detection - Anomaly identification

Author: Computer Security Project - Amrita University
Date: January 2026
================================================================================
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Output directory
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# PROFESSIONAL STYLE SETTINGS
# =============================================================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white'
})

# Professional Color Palette
COLORS = {
    'primary': '#2C3E50',      # Dark blue-gray
    'secondary': '#3498DB',    # Blue
    'accent': '#E74C3C',       # Red
    'success': '#27AE60',      # Green
    'warning': '#F39C12',      # Orange
    'info': '#9B59B6',         # Purple
    'light': '#ECF0F1',        # Light gray
    'dark': '#34495E'          # Dark gray
}


class TimeSeriesAnalyzer:
    """Professional Time Series Analysis for IDS Data"""
    
    def __init__(self):
        self.data = None
        self.hourly_data = None
        self.daily_data = None
        self.minute_data = None
        self.results = {}
        
    def load_and_prepare_data(self, sample_size=200000):
        """Load and prepare time series data"""
        print("=" * 70)
        print("LOADING AND PREPARING DATA")
        print("=" * 70)
        
        raw_csv_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                   "data", "raw_csv")
        
        csv_files = sorted([f for f in os.listdir(raw_csv_dir) if f.endswith('.csv')])
        print(f"Found {len(csv_files)} CSV files")
        
        all_data = []
        
        for csv_file in csv_files:
            file_path = os.path.join(raw_csv_dir, csv_file)
            print(f"  Loading: {csv_file}...")
            
            try:
                df = pd.read_csv(file_path, nrows=sample_size, low_memory=True)
                
                if 'Label' in df.columns:
                    df = df[df['Label'] != 'Label']
                
                if 'Timestamp' in df.columns:
                    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
                    df = df.dropna(subset=['Timestamp'])
                    df['is_attack'] = (df['Label'] != 'Benign').astype(int)
                    all_data.append(df[['Timestamp', 'Label', 'is_attack']])
                    
                    attack_count = df['is_attack'].sum()
                    print(f"    -> {len(df):,} records, {attack_count:,} attacks")
                    
            except Exception as e:
                print(f"    Error: {e}")
        
        if all_data:
            self.data = pd.concat(all_data, ignore_index=True)
            self.data = self.data.sort_values('Timestamp').reset_index(drop=True)
            self.data['hour'] = self.data['Timestamp'].dt.hour
            self.data['date'] = self.data['Timestamp'].dt.date
            self.data['day_of_week'] = self.data['Timestamp'].dt.dayofweek
            self.data['day_name'] = self.data['Timestamp'].dt.day_name()
            
            self._create_aggregations()
            
            total = len(self.data)
            attacks = self.data['is_attack'].sum()
            
            print(f"\n{'='*70}")
            print(f"TOTAL: {total:,} records | {attacks:,} attacks ({100*attacks/total:.1f}%)")
            print(f"Date Range: {self.data['Timestamp'].min()} to {self.data['Timestamp'].max()}")
            print("=" * 70)
    
    def _create_aggregations(self):
        """Create time-based aggregations"""
        # Hourly
        self.hourly_data = self.data.groupby(
            self.data['Timestamp'].dt.floor('H')
        ).agg({
            'is_attack': ['sum', 'count']
        }).reset_index()
        self.hourly_data.columns = ['timestamp', 'attacks', 'total']
        self.hourly_data['attack_rate'] = self.hourly_data['attacks'] / self.hourly_data['total']
        
        # Daily
        self.daily_data = self.data.groupby('date').agg({
            'is_attack': ['sum', 'count']
        }).reset_index()
        self.daily_data.columns = ['date', 'attacks', 'total']
        
        # Minute (for ACF)
        self.minute_data = self.data.groupby(
            self.data['Timestamp'].dt.floor('T')
        )['is_attack'].sum().reset_index()
        self.minute_data.columns = ['timestamp', 'attacks']
        
        print(f"\nAggregations: {len(self.hourly_data)} hourly | {len(self.daily_data)} daily | {len(self.minute_data)} minute")

    # =========================================================================
    # PLOT 1: TIME SERIES OVERVIEW
    # =========================================================================
    def plot_overview(self):
        """Clean time series overview"""
        print("\n" + "=" * 70)
        print("PLOT 1: TIME SERIES OVERVIEW")
        print("=" * 70)
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        # Daily attacks
        ax1 = axes[0]
        ax1.bar(range(len(self.daily_data)), self.daily_data['attacks'], 
                color=COLORS['secondary'], edgecolor='white', linewidth=0.5)
        ax1.set_xlabel('Day')
        ax1.set_ylabel('Attack Count')
        ax1.set_title('Daily Attack Volume')
        ax1.set_xticks(range(len(self.daily_data)))
        ax1.set_xticklabels([str(d)[-5:] for d in self.daily_data['date']], rotation=45, ha='right')
        
        # Hourly pattern
        ax2 = axes[1]
        ax2.plot(range(len(self.hourly_data)), self.hourly_data['attacks'], 
                 color=COLORS['secondary'], linewidth=1, alpha=0.8)
        ax2.fill_between(range(len(self.hourly_data)), self.hourly_data['attacks'], 
                         alpha=0.3, color=COLORS['secondary'])
        ax2.set_xlabel('Hour Index')
        ax2.set_ylabel('Attack Count')
        ax2.set_title('Hourly Attack Pattern (Continuous)')
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '01_time_series_overview.png'))
        plt.close()
        print("  Saved: 01_time_series_overview.png")

    # =========================================================================
    # PLOT 2: DAILY SEASONAL PATTERN (24-HOUR CYCLE)
    # =========================================================================
    def plot_daily_pattern(self):
        """24-hour repeating pattern - shows daily seasonality clearly"""
        print("\n" + "=" * 70)
        print("PLOT 2: DAILY SEASONAL PATTERN")
        print("=" * 70)
        
        fig = plt.figure(figsize=(16, 14))
        
        # Get hourly pattern by hour of day
        hourly_pattern = self.data.groupby('hour')['is_attack'].agg(['sum', 'mean', 'count']).reset_index()
        hourly_pattern.columns = ['hour', 'total_attacks', 'attack_rate', 'count']
        hourly_pattern = hourly_pattern.set_index('hour')
        
        # Ensure all 24 hours present
        for h in range(24):
            if h not in hourly_pattern.index:
                hourly_pattern.loc[h] = [0, 0, 0]
        hourly_pattern = hourly_pattern.sort_index()
        
        # Find peak hours
        q75 = hourly_pattern['total_attacks'].quantile(0.75)
        peak_hours = hourly_pattern[hourly_pattern['total_attacks'] >= q75].index.tolist()
        self.results['peak_hours'] = peak_hours
        
        # =====================================================================
        # SUBPLOT 1: Clear 24-Hour Cycle Bar Chart (Top)
        # =====================================================================
        ax1 = fig.add_subplot(3, 1, 1)
        
        colors = [COLORS['accent'] if h in peak_hours else COLORS['secondary'] for h in range(24)]
        bars = ax1.bar(range(24), hourly_pattern['total_attacks'], color=colors, 
                       edgecolor='white', linewidth=1, width=0.8)
        
        ax1.axhline(y=hourly_pattern['total_attacks'].mean(), color=COLORS['warning'], 
                   linestyle='--', linewidth=2.5, label=f"Mean: {hourly_pattern['total_attacks'].mean():,.0f}")
        
        ax1.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Total Attacks', fontsize=12, fontweight='bold')
        ax1.set_title('24-HOUR SEASONAL PATTERN\n(Peak Hours Highlighted in Red)', fontsize=14, fontweight='bold')
        ax1.set_xticks(range(24))
        ax1.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45, ha='right', fontsize=9)
        ax1.legend(loc='upper right', fontsize=10)
        ax1.set_xlim(-0.5, 23.5)
        
        # Add value labels on peak bars
        for h in peak_hours:
            ax1.annotate(f'{hourly_pattern.loc[h, "total_attacks"]:,.0f}', 
                        xy=(h, hourly_pattern.loc[h, 'total_attacks']), 
                        ha='center', va='bottom', fontsize=8, fontweight='bold', color=COLORS['accent'])
        
        # =====================================================================
        # SUBPLOT 2: Pattern Repeating Over Multiple Days (Middle)
        # =====================================================================
        ax2 = fig.add_subplot(3, 1, 2)
        
        # Create TOTAL pattern repeated 3 times (this shows the true seasonality)
        total_hourly = [hourly_pattern.loc[h, 'total_attacks'] for h in range(24)]
        
        # Repeat the total pattern 3 times
        repeated_pattern = total_hourly * 3
        hours_extended = list(range(72))
        
        # Plot the repeated total pattern (this IS the seasonality)
        ax2.plot(hours_extended, repeated_pattern, color=COLORS['accent'], 
                linewidth=3, label='Total Pattern (Repeated)')
        ax2.fill_between(hours_extended, repeated_pattern, alpha=0.3, color=COLORS['accent'])
        
        # Add vertical lines at day boundaries
        for boundary in [24, 48]:
            ax2.axvline(x=boundary, color=COLORS['dark'], linestyle='--', linewidth=2, alpha=0.7)
        
        # Label each 24-hour cycle
        for day_idx in range(3):
            start = day_idx * 24
            ax2.axvspan(start, start + 24, alpha=0.08, 
                       color=COLORS['secondary'] if day_idx % 2 == 0 else COLORS['info'])
            ax2.text(start + 12, max(repeated_pattern) * 0.92, f'Cycle {day_idx + 1}', 
                    ha='center', va='top', fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=COLORS['dark']))
        
        ax2.set_xlabel('Hour (Continuous over 3 Cycles)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Total Attack Count', fontsize=12, fontweight='bold')
        ax2.set_title('SEASONAL PATTERN REPEATED 3 TIMES\n(Same 24-Hour Cycle Shown 3x to Demonstrate Periodicity)', 
                     fontsize=14, fontweight='bold')
        ax2.set_xticks([0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72])
        ax2.set_xticklabels(['0h', '6h', '12h', '18h', '24h', '30h', '36h', '42h', '48h', '54h', '60h', '66h', '72h'], fontsize=9)
        ax2.set_xlim(0, 72)
        ax2.legend(loc='upper right', fontsize=10)
        
        # =====================================================================
        # SUBPLOT 3: Overlay All Days (Bottom)
        # =====================================================================
        ax3 = fig.add_subplot(3, 1, 3)
        
        # Plot each day as a separate line, all aligned to 0-24 hours
        unique_dates_all = sorted(self.data['date'].unique())
        cmap = plt.cm.viridis(np.linspace(0.2, 0.8, len(unique_dates_all)))
        
        for i, date in enumerate(unique_dates_all):
            day_data = self.data[self.data['date'] == date].groupby('hour')['is_attack'].sum()
            hours = list(day_data.index)
            attacks = list(day_data.values)
            ax3.plot(hours, attacks, color=cmap[i], linewidth=1.5, alpha=0.5, 
                    label=str(date)[-5:] if i < 5 else '')
        
        # Bold average pattern
        avg_pattern = self.data.groupby('hour')['is_attack'].mean() * len(unique_dates_all)
        ax3.plot(range(24), [hourly_pattern.loc[h, 'total_attacks'] / len(unique_dates_all) 
                            for h in range(24)], 
                color=COLORS['accent'], linewidth=4, marker='o', markersize=8, 
                label='AVERAGE PATTERN', zorder=10)
        
        # Highlight peak hours
        for h in peak_hours:
            ax3.axvspan(h - 0.4, h + 0.4, alpha=0.15, color=COLORS['accent'])
        
        ax3.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Attack Count', fontsize=12, fontweight='bold')
        ax3.set_title(f'ALL {len(unique_dates_all)} DAYS OVERLAID\n(Red Line = Average Pattern, Peak Hours: {peak_hours})', 
                     fontsize=14, fontweight='bold')
        ax3.set_xticks(range(24))
        ax3.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45, ha='right', fontsize=9)
        ax3.legend(loc='upper right', ncol=3, fontsize=9)
        ax3.set_xlim(-0.5, 23.5)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '02_daily_seasonal_pattern.png'))
        plt.close()
        print("  Saved: 02_daily_seasonal_pattern.png")
        print(f"  Peak Hours: {peak_hours}")

    # =========================================================================
    # PLOT 3: WEEKLY PATTERN
    # =========================================================================
    def plot_weekly_pattern(self):
        """Weekly pattern analysis"""
        print("\n" + "=" * 70)
        print("PLOT 3: WEEKLY PATTERN")
        print("=" * 70)
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        
        # Top: Attacks by day of week
        ax1 = axes[0]
        day_attacks = self.data.groupby('day_of_week')['is_attack'].sum()
        
        colors = [COLORS['accent'] if day_attacks.get(d, 0) >= day_attacks.quantile(0.6) 
                  else COLORS['secondary'] for d in range(7)]
        
        ax1.bar(range(7), [day_attacks.get(d, 0) for d in range(7)], 
                color=colors, edgecolor='white', linewidth=0.5)
        ax1.set_xlabel('Day of Week')
        ax1.set_ylabel('Total Attacks')
        ax1.set_title('Attack Distribution by Day of Week')
        ax1.set_xticks(range(7))
        ax1.set_xticklabels(days)
        
        # Bottom: Heatmap (Day x Hour)
        ax2 = axes[1]
        
        heatmap_data = self.data.groupby(['day_of_week', 'hour'])['is_attack'].sum().unstack(fill_value=0)
        
        # Ensure all hours and days present
        for h in range(24):
            if h not in heatmap_data.columns:
                heatmap_data[h] = 0
        for d in range(7):
            if d not in heatmap_data.index:
                heatmap_data.loc[d] = 0
        
        heatmap_data = heatmap_data.reindex(columns=range(24), fill_value=0)
        heatmap_data = heatmap_data.sort_index()
        
        im = ax2.imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')
        plt.colorbar(im, ax=ax2, label='Attack Count', shrink=0.8)
        
        ax2.set_xlabel('Hour of Day')
        ax2.set_ylabel('Day of Week')
        ax2.set_title('Attack Heatmap: Day of Week x Hour of Day')
        ax2.set_xticks(range(24))
        ax2.set_xticklabels([f'{h:02d}' for h in range(24)], fontsize=8)
        ax2.set_yticks(range(7))
        ax2.set_yticklabels(days)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '03_weekly_pattern.png'))
        plt.close()
        print("  Saved: 03_weekly_pattern.png")

    # =========================================================================
    # PLOT 4: PEAK HOURS ANALYSIS
    # =========================================================================
    def plot_peak_hours(self):
        """Detailed peak hours analysis"""
        print("\n" + "=" * 70)
        print("PLOT 4: PEAK HOURS ANALYSIS")
        print("=" * 70)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        hourly_stats = self.data.groupby('hour').agg({
            'is_attack': ['sum', 'count', 'mean']
        }).reset_index()
        hourly_stats.columns = ['hour', 'attacks', 'total', 'rate']
        hourly_stats['rate'] = hourly_stats['rate'] * 100
        hourly_stats = hourly_stats.set_index('hour')
        
        # Ensure all 24 hours present
        for h in range(24):
            if h not in hourly_stats.index:
                hourly_stats.loc[h] = [0, 0, 0]
        hourly_stats = hourly_stats.sort_index()
        
        # Categorize hours
        q75 = hourly_stats['attacks'].quantile(0.75)
        q25 = hourly_stats['attacks'].quantile(0.25)
        
        # Plot 1: Attack count with categories
        ax1 = axes[0, 0]
        colors = [COLORS['accent'] if hourly_stats.loc[h, 'attacks'] >= q75 
                  else COLORS['success'] if hourly_stats.loc[h, 'attacks'] <= q25 
                  else COLORS['warning'] for h in hourly_stats.index]
        
        ax1.bar(hourly_stats.index, hourly_stats['attacks'], color=colors, edgecolor='white')
        ax1.axhline(y=q75, color='red', linestyle='--', label=f'High ({q75:,.0f})')
        ax1.axhline(y=q25, color='green', linestyle='--', label=f'Low ({q25:,.0f})')
        ax1.set_xlabel('Hour')
        ax1.set_ylabel('Attack Count')
        ax1.set_title('Hourly Attacks (Red=Peak, Green=Low)')
        ax1.legend(fontsize=8)
        ax1.set_xticks(range(0, 24, 2))
        
        # Plot 2: Attack rate
        ax2 = axes[0, 1]
        ax2.plot(hourly_stats.index, hourly_stats['rate'], color=COLORS['secondary'], 
                linewidth=2, marker='o', markersize=5)
        ax2.fill_between(hourly_stats.index, hourly_stats['rate'], alpha=0.3, color=COLORS['secondary'])
        ax2.set_xlabel('Hour')
        ax2.set_ylabel('Attack Rate (%)')
        ax2.set_title('Attack Rate by Hour')
        ax2.set_xticks(range(0, 24, 2))
        
        # Plot 3: Top 5 peak hours
        ax3 = axes[1, 0]
        top5 = hourly_stats.nlargest(5, 'attacks')
        ax3.barh(range(5), top5['attacks'].values, color=COLORS['accent'], edgecolor='white')
        ax3.set_yticks(range(5))
        ax3.set_yticklabels([f'{h:02d}:00' for h in top5.index])
        ax3.set_xlabel('Attack Count')
        ax3.set_title('Top 5 Peak Attack Hours')
        ax3.invert_yaxis()
        
        # Plot 4: Bottom 5 hours
        ax4 = axes[1, 1]
        bottom5 = hourly_stats.nsmallest(5, 'attacks')
        ax4.barh(range(5), bottom5['attacks'].values, color=COLORS['success'], edgecolor='white')
        ax4.set_yticks(range(5))
        ax4.set_yticklabels([f'{h:02d}:00' for h in bottom5.index])
        ax4.set_xlabel('Attack Count')
        ax4.set_title('5 Lowest Attack Hours')
        ax4.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '04_peak_hours_analysis.png'))
        plt.close()
        print("  Saved: 04_peak_hours_analysis.png")
        print(f"  Top Peak Hours: {list(hourly_stats.nlargest(3, 'attacks').index)}")

    # =========================================================================
    # PLOT 5: TIME SERIES DECOMPOSITION
    # =========================================================================
    def plot_decomposition(self):
        """Seasonal decomposition: Trend + Seasonal + Residual"""
        print("\n" + "=" * 70)
        print("PLOT 5: TIME SERIES DECOMPOSITION")
        print("=" * 70)
        
        ts = self.hourly_data.set_index('timestamp')['attacks']
        
        # Decompose with period=24 (daily seasonality)
        period = min(24, len(ts) // 3)
        decomposition = seasonal_decompose(ts, model='additive', period=period)
        
        fig, axes = plt.subplots(4, 1, figsize=(14, 12))
        
        # Original
        axes[0].plot(decomposition.observed, color=COLORS['primary'], linewidth=1)
        axes[0].set_ylabel('Observed')
        axes[0].set_title('Time Series Decomposition (Additive Model)')
        
        # Trend
        axes[1].plot(decomposition.trend, color=COLORS['secondary'], linewidth=2)
        axes[1].set_ylabel('Trend')
        
        # Seasonal
        axes[2].plot(decomposition.seasonal, color=COLORS['success'], linewidth=1)
        axes[2].set_ylabel('Seasonal')
        
        # Residual
        axes[3].plot(decomposition.resid, color=COLORS['warning'], linewidth=1, alpha=0.7)
        axes[3].set_ylabel('Residual')
        axes[3].set_xlabel('Time')
        
        for ax in axes:
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '05_decomposition.png'))
        plt.close()
        print("  Saved: 05_decomposition.png")

    # =========================================================================
    # PLOT 6: STATIONARITY TESTS
    # =========================================================================
    def plot_stationarity(self):
        """ADF and KPSS stationarity tests"""
        print("\n" + "=" * 70)
        print("PLOT 6: STATIONARITY TESTS")
        print("=" * 70)
        
        ts = self.hourly_data['attacks'].dropna()
        
        # ADF Test
        adf_result = adfuller(ts, autolag='AIC')
        adf_stat, adf_pval = adf_result[0], adf_result[1]
        adf_stationary = adf_pval < 0.05
        
        # KPSS Test
        kpss_result = kpss(ts, regression='c', nlags='auto')
        kpss_stat, kpss_pval = kpss_result[0], kpss_result[1]
        kpss_stationary = kpss_pval > 0.05
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Time series with rolling stats
        ax1 = axes[0, 0]
        rolling_mean = ts.rolling(window=24).mean()
        rolling_std = ts.rolling(window=24).std()
        
        ax1.plot(ts.values, color=COLORS['primary'], alpha=0.5, label='Original', linewidth=1)
        ax1.plot(rolling_mean.values, color=COLORS['accent'], linewidth=2, label='Rolling Mean (24h)')
        ax1.plot(rolling_std.values, color=COLORS['success'], linewidth=2, label='Rolling Std (24h)')
        ax1.set_title('Time Series with Rolling Statistics')
        ax1.set_xlabel('Hour Index')
        ax1.set_ylabel('Attack Count')
        ax1.legend()
        
        # Plot 2: Distribution
        ax2 = axes[0, 1]
        ax2.hist(ts.values, bins=30, color=COLORS['secondary'], edgecolor='white', density=True, alpha=0.7)
        
        # Fit normal
        mu, std = stats.norm.fit(ts.values)
        x = np.linspace(ts.min(), ts.max(), 100)
        ax2.plot(x, stats.norm.pdf(x, mu, std), color=COLORS['accent'], linewidth=2, 
                label=f'Normal Fit (mu={mu:.0f}, sigma={std:.0f})')
        ax2.set_title('Distribution of Attack Counts')
        ax2.set_xlabel('Attack Count')
        ax2.set_ylabel('Density')
        ax2.legend()
        
        # Plot 3: ADF Test Result
        ax3 = axes[1, 0]
        ax3.axis('off')
        adf_text = f"""
        AUGMENTED DICKEY-FULLER (ADF) TEST
        -----------------------------------
        
        Test Statistic: {adf_stat:.4f}
        P-Value: {adf_pval:.6f}
        
        Result: {'STATIONARY' if adf_stationary else 'NON-STATIONARY'}
        
        (H0: Series has unit root / non-stationary)
        (Reject H0 if p < 0.05)
        """
        color = 'lightgreen' if adf_stationary else 'lightyellow'
        ax3.text(0.5, 0.5, adf_text, transform=ax3.transAxes, fontsize=12, 
                verticalalignment='center', horizontalalignment='center',
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))
        
        # Plot 4: KPSS Test Result
        ax4 = axes[1, 1]
        ax4.axis('off')
        kpss_text = f"""
        KPSS TEST
        -----------------------------------
        
        Test Statistic: {kpss_stat:.4f}
        P-Value: {kpss_pval:.4f}
        
        Result: {'STATIONARY' if kpss_stationary else 'NON-STATIONARY'}
        
        (H0: Series is stationary)
        (Reject H0 if p < 0.05)
        """
        color = 'lightgreen' if kpss_stationary else 'lightyellow'
        ax4.text(0.5, 0.5, kpss_text, transform=ax4.transAxes, fontsize=12, 
                verticalalignment='center', horizontalalignment='center',
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))
        
        self.results['adf_pvalue'] = adf_pval
        self.results['kpss_pvalue'] = kpss_pval
        self.results['is_stationary'] = adf_stationary and kpss_stationary
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '06_stationarity_tests.png'))
        plt.close()
        print("  Saved: 06_stationarity_tests.png")
        print(f"  ADF: {'STATIONARY' if adf_stationary else 'NON-STATIONARY'} (p={adf_pval:.6f})")
        print(f"  KPSS: {'STATIONARY' if kpss_stationary else 'NON-STATIONARY'} (p={kpss_pval:.4f})")

    # =========================================================================
    # PLOT 7: ACF / PACF ANALYSIS
    # =========================================================================
    def plot_acf_pacf(self):
        """ACF and PACF with proper interpretation"""
        print("\n" + "=" * 70)
        print("PLOT 7: ACF / PACF ANALYSIS")
        print("=" * 70)
        
        # Use minute data for better resolution
        ts = self.minute_data['attacks'].dropna().values
        n = len(ts)
        
        # Check stationarity first
        adf_pval = adfuller(ts, autolag='AIC')[1]
        is_stationary = adf_pval < 0.05
        d_value = 0 if is_stationary else 1
        
        print(f"  ADF p-value: {adf_pval:.6f} -> {'STATIONARY' if is_stationary else 'NON-STATIONARY'}")
        print(f"  Using d = {d_value}")
        
        # Use appropriate series
        if is_stationary:
            analysis_ts = ts
            series_label = "Original (Stationary)"
        else:
            analysis_ts = np.diff(ts)
            series_label = "Differenced (d=1)"
        
        max_lags = min(40, len(analysis_ts) // 4)
        
        # Calculate ACF and PACF
        acf_vals = acf(analysis_ts, nlags=max_lags, fft=True)
        pacf_vals = pacf(analysis_ts, nlags=max_lags, method='ywm')
        
        conf = 1.96 / np.sqrt(len(analysis_ts))
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # ACF Plot
        ax1 = axes[0]
        lags = np.arange(len(acf_vals))
        markerline, stemlines, baseline = ax1.stem(lags, acf_vals, linefmt='-', markerfmt='o', basefmt=' ')
        plt.setp(stemlines, color=COLORS['secondary'], linewidth=1.5)
        plt.setp(markerline, color=COLORS['secondary'], markersize=5)
        
        ax1.axhline(y=0, color='black', linewidth=0.5)
        ax1.axhline(y=conf, color=COLORS['accent'], linestyle='--', linewidth=1.5, label='95% CI')
        ax1.axhline(y=-conf, color=COLORS['accent'], linestyle='--', linewidth=1.5)
        ax1.fill_between(lags, -conf, conf, alpha=0.1, color=COLORS['accent'])
        
        ax1.set_xlabel('Lag')
        ax1.set_ylabel('ACF')
        ax1.set_title(f'Autocorrelation Function (ACF)\n{series_label}')
        ax1.set_xlim(-1, max_lags + 1)
        ax1.set_ylim(-1, 1)
        ax1.legend(loc='upper right')
        
        # PACF Plot
        ax2 = axes[1]
        markerline2, stemlines2, baseline2 = ax2.stem(lags, pacf_vals, linefmt='-', markerfmt='o', basefmt=' ')
        plt.setp(stemlines2, color=COLORS['info'], linewidth=1.5)
        plt.setp(markerline2, color=COLORS['info'], markersize=5)
        
        ax2.axhline(y=0, color='black', linewidth=0.5)
        ax2.axhline(y=conf, color=COLORS['accent'], linestyle='--', linewidth=1.5, label='95% CI')
        ax2.axhline(y=-conf, color=COLORS['accent'], linestyle='--', linewidth=1.5)
        ax2.fill_between(lags, -conf, conf, alpha=0.1, color=COLORS['accent'])
        
        ax2.set_xlabel('Lag')
        ax2.set_ylabel('PACF')
        ax2.set_title(f'Partial Autocorrelation Function (PACF)\n{series_label}')
        ax2.set_xlim(-1, max_lags + 1)
        ax2.set_ylim(-1, 1)
        ax2.legend(loc='upper right')
        
        # Add ARIMA guidance as suptitle
        fig.suptitle(f'ACF/PACF for ARIMA Order Selection | d = {d_value}', 
                     fontsize=12, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '07_acf_pacf_analysis.png'))
        plt.close()
        print("  Saved: 07_acf_pacf_analysis.png")
        print(f"  ACF Lag-1: {acf_vals[1]:.4f}")

    # =========================================================================
    # PLOT 8: ATTACK BURST DETECTION
    # =========================================================================
    def plot_bursts(self):
        """Detect and visualize attack bursts"""
        print("\n" + "=" * 70)
        print("PLOT 8: ATTACK BURST DETECTION")
        print("=" * 70)
        
        ts = self.hourly_data.copy()
        
        # IQR method for outliers
        Q1 = ts['attacks'].quantile(0.25)
        Q3 = ts['attacks'].quantile(0.75)
        IQR = Q3 - Q1
        threshold = Q3 + 1.5 * IQR
        
        ts['is_burst'] = ts['attacks'] > threshold
        bursts = ts[ts['is_burst']]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Time series with bursts highlighted
        ax1 = axes[0, 0]
        ax1.plot(range(len(ts)), ts['attacks'], color=COLORS['secondary'], linewidth=1, alpha=0.7)
        ax1.fill_between(range(len(ts)), ts['attacks'], alpha=0.3, color=COLORS['secondary'])
        
        if len(bursts) > 0:
            burst_idx = ts[ts['is_burst']].index.tolist()
            ax1.scatter([ts.index.get_loc(i) for i in burst_idx], 
                       ts.loc[burst_idx, 'attacks'], 
                       color=COLORS['accent'], s=80, zorder=5, marker='*', label='Burst')
        
        ax1.axhline(y=threshold, color=COLORS['accent'], linestyle='--', linewidth=2, 
                   label=f'Threshold: {threshold:,.0f}')
        ax1.set_title('Attack Time Series with Burst Detection')
        ax1.set_xlabel('Hour Index')
        ax1.set_ylabel('Attack Count')
        ax1.legend()
        
        # Plot 2: Distribution with threshold
        ax2 = axes[0, 1]
        ax2.hist(ts['attacks'], bins=30, color=COLORS['secondary'], edgecolor='white', alpha=0.7)
        ax2.axvline(x=threshold, color=COLORS['accent'], linestyle='--', linewidth=2, 
                   label=f'Burst Threshold: {threshold:,.0f}')
        ax2.axvline(x=ts['attacks'].median(), color=COLORS['success'], linestyle='-', linewidth=2, 
                   label=f'Median: {ts["attacks"].median():,.0f}')
        ax2.set_title('Distribution of Hourly Attacks')
        ax2.set_xlabel('Attack Count')
        ax2.set_ylabel('Frequency')
        ax2.legend()
        
        # Plot 3: Burst statistics
        ax3 = axes[1, 0]
        ax3.axis('off')
        
        burst_pct = 100 * len(bursts) / len(ts)
        stats_text = f"""
        ATTACK BURST STATISTICS
        -----------------------
        
        Total Hours Analyzed: {len(ts)}
        Burst Hours Detected: {len(bursts)}
        Burst Percentage: {burst_pct:.1f}%
        
        Threshold (Q3 + 1.5 x IQR): {threshold:,.0f}
        Max Attack Count: {ts['attacks'].max():,.0f}
        Mean Attack Count: {ts['attacks'].mean():,.0f}
        """
        ax3.text(0.5, 0.5, stats_text, transform=ax3.transAxes, fontsize=12, 
                verticalalignment='center', horizontalalignment='center',
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        # Plot 4: Burst hours by hour of day
        ax4 = axes[1, 1]
        if len(bursts) > 0:
            burst_hours = pd.to_datetime(bursts['timestamp']).dt.hour.value_counts().sort_index()
            ax4.bar(burst_hours.index, burst_hours.values, color=COLORS['accent'], edgecolor='white')
            ax4.set_title('Burst Events by Hour of Day')
            ax4.set_xlabel('Hour')
            ax4.set_ylabel('Number of Bursts')
            ax4.set_xticks(range(0, 24, 2))
        else:
            ax4.text(0.5, 0.5, 'No bursts detected', transform=ax4.transAxes, 
                    ha='center', va='center', fontsize=14)
            ax4.set_title('Burst Events by Hour of Day')
        
        self.results['burst_count'] = len(bursts)
        self.results['burst_threshold'] = threshold
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '08_burst_detection.png'))
        plt.close()
        print("  Saved: 08_burst_detection.png")
        print(f"  Bursts Detected: {len(bursts)} ({burst_pct:.1f}%)")

    # =========================================================================
    # GENERATE SUMMARY REPORT
    # =========================================================================
    def generate_report(self):
        """Generate text summary report"""
        print("\n" + "=" * 70)
        print("GENERATING SUMMARY REPORT")
        print("=" * 70)
        
        report = f"""
{'='*70}
              TIME SERIES ANALYSIS SUMMARY REPORT
              IDS Network Traffic Analysis
{'='*70}
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*70}

1. DATA OVERVIEW
----------------
   Total Records: {len(self.data):,}
   Total Attacks: {self.data['is_attack'].sum():,}
   Attack Rate: {100*self.data['is_attack'].mean():.1f}%
   Date Range: {self.data['Timestamp'].min()} to {self.data['Timestamp'].max()}

2. PEAK HOURS ANALYSIS
----------------------
   Peak Attack Hours: {self.results.get('peak_hours', 'N/A')}
   
3. STATIONARITY TESTS
---------------------
   ADF Test p-value: {self.results.get('adf_pvalue', 'N/A')}
   KPSS Test p-value: {self.results.get('kpss_pvalue', 'N/A')}
   Series Stationary: {self.results.get('is_stationary', 'N/A')}

4. BURST DETECTION
------------------
   Burst Events: {self.results.get('burst_count', 'N/A')}
   Burst Threshold: {self.results.get('burst_threshold', 'N/A')}

5. PLOTS GENERATED
------------------
   [1] 01_time_series_overview.png
   [2] 02_daily_seasonal_pattern.png
   [3] 03_weekly_pattern.png
   [4] 04_peak_hours_analysis.png
   [5] 05_decomposition.png
   [6] 06_stationarity_tests.png
   [7] 07_acf_pacf_analysis.png
   [8] 08_burst_detection.png

{'='*70}
                         END OF REPORT
{'='*70}
"""
        
        report_path = os.path.join(OUTPUT_DIR, 'analysis_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(report)
        print(f"  Report saved: analysis_report.txt")

    # =========================================================================
    # RUN ALL ANALYSES
    # =========================================================================
    def run_all(self):
        """Execute complete analysis pipeline"""
        print("\n" + "=" * 70)
        print("STARTING TIME SERIES ANALYSIS")
        print("=" * 70)
        
        try:
            self.load_and_prepare_data()
            self.plot_overview()
            self.plot_daily_pattern()
            self.plot_weekly_pattern()
            self.plot_peak_hours()
            self.plot_decomposition()
            self.plot_stationarity()
            self.plot_acf_pacf()
            self.plot_bursts()
            self.generate_report()
            
            print("\n" + "=" * 70)
            print("ALL ANALYSES COMPLETED SUCCESSFULLY!")
            print(f"Output: {OUTPUT_DIR}")
            print("=" * 70)
            
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    analyzer = TimeSeriesAnalyzer()
    analyzer.run_all()
