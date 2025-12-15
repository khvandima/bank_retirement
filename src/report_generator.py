import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from IPython.display import HTML, display
from io import BytesIO
import base64
import inspect

class ReportGenerator:
    """
    A unified class to generate a research report, containing both
    report generation logic and plotting methods.
    """
    def __init__(self, title='EDA Report'):
        self.title = title
        self.comments = []
        self.sections = []
        self.generated_tables = []
        self.generated_charts = []
        self.current_section = None
        self.report_html = ""

    # --- Report Generation Methods ---

    def add_comment(self, comment, code_block=None, section=None):
        """Adds a descriptive comment to the report, with an optional code block."""
        comment_entry = {
            'comment': comment,
            'code': code_block,
            'section': section if section else self.current_section
        }
        self.comments.append(comment_entry)

        if section and section != self.current_section:
            self.current_section = section
            self.sections.append(section)

    def add_table(self, df, title=None, highlight_max=False, highlight_min=False, comment=None):
        """Adds a pandas DataFrame as a table to the report."""
        styled_df = df.style.set_properties(**{
            'background-color': '#f8f8f8',
            'border': '1px solid #ddd',
            'padding': '5px 10px',
            'color': '#333333'
        })

        if highlight_max:
            styled_df = styled_df.highlight_max(color='#d4edda')
        if highlight_min:
            styled_df = styled_df.highlight_min(color='#f8d7da')

        table_entry = {
            'title': title,
            'table': styled_df,
            'section': self.current_section,
            'comment': comment
        }
        self.generated_tables.append(table_entry)

    def add_chart(self, chart_function, title=None, section=None, comment=None, **kwargs):
        """Adds a chart to the report by providing a plotting function."""
        if chart_function is None:
            raise ValueError("chart_function cannot be None")

        if not callable(chart_function):
            raise TypeError("chart_function must be a callable function")
            
        chart_entry = {
            'function': chart_function,
            'title': title,
            'section': section if section else self.current_section,
            'comment': comment,
            'kwargs': kwargs
        }
        self.generated_charts.append(chart_entry)

    def _plot_to_html(self, plot_function, **kwargs):
        """
        Converts a matplotlib plot to an HTML image string.
        This version is robust and handles both types of plotting functions.
        """
        fig = None
        
        try:
            # Check if the function is a multi-plot function that returns a figure
            # This is a robust check for our specific multi-plot functions
            multi_plot_functions = [
                self.show_continuous_variable_plots,
                self.show_confusion_matrix
            ]
            
            if plot_function in multi_plot_functions:
                # If it's a multi-plot function, it returns the figure directly
                fig = plot_function(**kwargs)
            else:
                # For all other functions, create a figure and pass an ax object
                fig, ax = plt.subplots(figsize=(8, 6))
                if 'ax' in inspect.signature(plot_function).parameters:
                    plot_function(ax=ax, **kwargs)
                else:
                    # Fallback if the function doesn't accept 'ax'
                    plot_function(**kwargs)
                
                if 'title' in kwargs and ax:
                    ax.set_title(kwargs['title'])

        except Exception as e:
            if fig:
                plt.close(fig)
            raise RuntimeError(f"Failed to generate plot: {str(e)}")

        if fig is None:
            raise RuntimeError("Plotting function did not return a figure and no figure was created.")
        
        buffer = BytesIO()
        fig.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
        buffer.seek(0)
        plt.close(fig)
        img_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return f'<img src="data:image/png;base64,{img_str}" style="max-width:100%;">'

    def generate_report(self):
        """Generates the full HTML report as a string."""
        report = f"""<!DOCTYPE html>
<html>
<head>
    <title>{self.title}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            background-color: white;
        }}
        .report-container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        .header {{
            text-align: center;
            padding: 20px 0;
            border-bottom: 2px solid #eee;
        }}
        .section {{
            margin: 30px 0;
        }}
        .section-title {{
            background-color: #343a40;
            color: white;
            padding: 10px 15px;
            border-radius: 5px;
            font-size: 1.2em;
        }}
        .comment {{
            background-color: #f8f9fa;
            border-left: 4px solid #6c757d;
            padding: 15px;
            margin: 15px 0;
            border-radius: 0 5px 5px 0;
        }}
        .comment-under-table {{
            margin-top: -5px;
            margin-bottom: 20px;
            border-left: 4px solid #4a90e2;
            background-color: #f0f7ff;
        }}
        .chart-comment {{
            margin: 10px 0 25px 0;
            padding: 10px 15px;
            background-color: #f8f9fa;
            border-left: 4px solid #6c757d;
            font-size: 0.95em;
            color: #495057;
        }}
        .chart-comment .comment-text {{
            margin: 0;
        }}
        .code-block {{
            background-color: #f0f0f0;
            padding: 10px;
            border-radius: 5px;
            font-family: monospace;
            white-space: pre-wrap;
            margin: 10px 0;
        }}
        .table-title, .chart-title {{
            font-weight: bold;
            margin: 20px 0 10px 0;
            color: #495057;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th {{
            background-color: #343a40;
            color: white;
            padding: 10px;
            text-align: left;
        }}
        td {{
            padding: 8px 10px;
            border-bottom: 1px solid #ddd;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        .chart-container {{
            margin: 20px 0;
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="report-container">
        <div class="header">
            <h1>{self.title}</h1>
        </div>"""

        all_sections = sorted(list(set(
            [c['section'] for c in self.comments if c['section']] +
            [t['section'] for t in self.generated_tables if t['section']] +
            [c['section'] for c in self.generated_charts if c['section']]
        )))

        # Add unsectioned content first
        report += '<div class="section">'
        for comment in [c for c in self.comments if not c['section']]:
            report += f"""
            <div class="comment">
                <div class="comment-text">{comment['comment']}</div>
                {f'<div class="code-block">{comment["code"]}</div>' if comment["code"] else ''}
            </div>"""

        for table in [t for t in self.generated_tables if not t['section']]:
            if table['title']:
                report += f'<div class="table-title">{table["title"]}</div>'
            report += table['table'].to_html()
            if table.get('comment'):
                report += f"""
                <div class="comment comment-under-table">
                    <div class="comment-text">{table['comment']}</div>
                </div>"""

        for chart in [c for c in self.generated_charts if not c['section']]:
            if chart['title']:
                report += f'<div class="chart-title">{chart["title"]}</div>'
            try:
                report += f'<div class="chart-container">{self._plot_to_html(chart["function"], **chart["kwargs"])}</div>'
            except Exception as e:
                report += f'<div class="comment" style="color:red">Chart failed to render: {str(e)}</div>'
            if chart.get('comment'):
                report += f"""
                <div class="chart-comment">
                    <div class="comment-text">{chart['comment']}</div>
                </div>"""

        report += '</div>'

        # Add sectioned content
        for section in all_sections:
            if section:
                report += f'<div class="section"><div class="section-title">{section}</div>'

                for comment in [c for c in self.comments if c['section'] == section]:
                    report += f"""
                    <div class="comment">
                        <div class="comment-text">{comment['comment']}</div>
                        {f'<div class="code-block">{comment["code"]}</div>' if comment["code"] else ''}
                    </div>"""

                for table in [t for t in self.generated_tables if t['section'] == section]:
                    if table['title']:
                        report += f'<div class="table-title">{table["title"]}</div>'
                    report += table['table'].to_html()
                    if table.get('comment'):
                        report += f"""
                        <div class="comment comment-under-table">
                            <div class="comment-text">{table['comment']}</div>
                        </div>"""

                for chart in [c for c in self.generated_charts if c['section'] == section]:
                    if chart['title']:
                        report += f'<div class="chart-title">{chart["title"]}</div>'
                    try:
                        report += f'<div class="chart-container">{self._plot_to_html(chart["function"], **chart["kwargs"])}</div>'
                    except Exception as e:
                        report += f'<div class="comment" style="color:red">Chart failed to render: {str(e)}</div>'
                    if chart.get('comment'):
                        report += f"""
                        <div class="chart-comment">
                            <div class="comment-text">{chart['comment']}</div>
                        </div>"""

                report += '</div>'

        report += """
            </div>
        </body>
        </html>"""

        self.report_html = report
        return report

    def display_report(self):
        """Displays the report in the notebook."""
        display(HTML(self.report_html))

    def save_report(self, filename="research_report.html"):
        """Saves the report to an HTML file."""
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(self.report_html)
        print(f"Report saved as {filename}")

    # --- Plotting Methods ---

    def show_continuous_variable_plots(self, df, variable):
        """
        Creates and returns a figure with histogram, QQ-plot, and boxplot
        for a single continuous variable.
        """
        for var in variable:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            missing_pct = (df[var].isna().sum() / len(df)) * 100
            mean_val = df[var].mean()
            median_val = df[var].median()
            std_val = df[var].std()

            stats_text = (
                f"Mean: {mean_val:.2f} | Median: {median_val:.2f}\n"
                f"Std: {std_val:.2f} | Missing: {missing_pct:.2f}%"
            )

            sns.histplot(df[var], kde=True, bins=30, ax=axes[0])
            axes[0].axvline(mean_val, color='r', linestyle='--', linewidth=1, label='Mean')
            axes[0].axvline(median_val, color='g', linestyle='-', linewidth=1, label='Median')
            axes[0].legend()
            axes[0].set_title(f'Distribution of {var}')
            axes[0].set_xlabel(var)
            axes[0].set_ylabel('Frequency')

            stats.probplot(df[var], dist='norm', plot=axes[1])
            axes[1].set_title(f'Normality check for {var}')
            axes[1].set_xlabel('Theoretical Quantiles')
            axes[1].set_ylabel('Ordered Values')
            axes[1].get_lines()[1].set_color('red')

            sns.boxplot(x=df[var], ax=axes[2])
            axes[2].set_title(f'Boxplot for {var}')

            fig.suptitle(f'Variable analysis: {var}', fontsize=12)
            fig.text(
                0.5, 0.90, stats_text, ha='center', va='top', fontsize=12,
                bbox=dict(facecolor='white', alpha=0.5)
            )

            plt.tight_layout(rect=[0, 0, 1, 0.90])
            return fig

    def show_piechart(self, df, var, ax=None, cmap='Set1'):
        if ax is None:
            fig, ax = plt.subplots()
        
        df[var].value_counts().plot(
            kind='pie',
            autopct='%1.1f%%',
            cmap=cmap,
            startangle=90,
            wedgeprops={'edgecolor': 'black', 'linewidth': 1},
            ax=ax
        )
        ax.set_title(f'Variable {var} by shares')
        ax.set_ylabel('')

    def show_countplot_by_target(self, df, var, target, ax=None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        percent_data = df.groupby(var)[target].value_counts(normalize=True).mul(100).rename('Percentage').reset_index()

        sns.barplot(
            data=percent_data,
            x=var,
            y='Percentage',
            hue=target,
            ax=ax
        )

        for p in ax.patches:
            ax.annotate(
                f'{p.get_height():.1f}%',
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center',
                va='bottom',
                xytext=(0, 5),
                textcoords='offset points'
            )

        ax.set_title(f'Target by {var}')
        ax.set_ylabel('Percentage (%)')

    def show_num_corr_heatmap(self, df, ax=None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
            
        corr = df.corr(method='pearson')
        mask = np.triu(np.ones_like(corr, dtype=bool))
        cmap = sns.color_palette('icefire', as_cmap=True)

        sns.heatmap(
            corr,
            mask=mask,
            cmap=cmap,
            vmax=1.0,
            vmin=-1.0,
            center=0,
            annot=True,
            square=False,
            linewidths=0.5,
            cbar_kws={'shrink': 0.75},
            ax=ax
        )
        ax.set_title('Numerical features correlation (Pearson)', fontsize=20, y=1.05)
        plt.tight_layout()

    def show_scatterplot_by_target(self, df, target, x_var, y_var, ax=None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))

        sns.set_theme(
            style='whitegrid',
            context='notebook',
            rc={
                'axes.facecolor': '#F5F5F5',
                'grid.color': 'gray',
                'axes.edgecolor': '.3'
            }
        )

        sns.scatterplot(
            data=df,
            x=x_var,
            y=y_var,
            hue=df[target],
            palette='bright',
            alpha=0.9,
            edgecolor='white',
            linewidth=0.5,
            sizes=(20, 200),
            legend='auto',
            ax=ax
        )
        ax.set_title(f'{x_var} vs {y_var} by {target}')
        plt.tight_layout()
    
    def show_confusion_matrix(self, model, X_train_pred, X_test_pred, y_train, y_test):
        """Creates and returns a figure with confusion matrices for a model."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        cm_train = confusion_matrix(y_train, X_train_pred)
        cm_test = confusion_matrix(y_test, X_test_pred)

        sns.heatmap(cm_train, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                    xticklabels=['Predicted 0', 'Predicted 1'],
                    yticklabels=['Actual 0', 'Actual 1'])
        axes[0].set_xlabel('Predicted Label')
        axes[0].set_ylabel('True Label')
        axes[0].set_title('Confusion Matrix on TrainSet')

        sns.heatmap(cm_test, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                    xticklabels=['Predicted 0', 'Predicted 1'],
                    yticklabels=['Actual 0', 'Actual 1'])
        axes[1].set_xlabel('Predicted Label')
        axes[1].set_ylabel('True Label')
        axes[1].set_title('Confusion Matrix on TestSet')

        fig.suptitle(f'Confusion Matrix of {model} on train and test sets', fontsize=16)
        plt.tight_layout()
        return fig

    def show_metrics(self, model, X_train_pred, X_test_pred, y_train, y_test):
        # This function prints text, it is not a plotting function, so no changes needed
        print(f'{model}')
        print()
        print(f'Train set: {roc_auc_score(y_train, X_train_pred)}')
        print(f'Test set: {roc_auc_score(y_test, X_test_pred)}')
        print()
        print(f'Accuracy score {roc_auc_score(y_test, X_test_pred)}')
        print()
        print('Classification report:')
        print(classification_report(y_test, X_test_pred))

