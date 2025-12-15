import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, accuracy_score

class Visualizer:
    @staticmethod
    def show_continuous_variable_plots(df, variable, ax=None):
        for var in variable:
            # Compute statistics
            missing_pct = (df[var].isna().sum() / len(df)) * 100
            mean_val = df[var].mean()
            median_val = df[var].median()
            std_val = df[var].std()

            # Create stats text
            stats_text = (
                f"Mean: {mean_val:.2f} | Median: {median_val:.2f}\n"
                f"Std: {std_val:.2f} | Missing: {missing_pct:.2f}%"
            )

            if ax is None:
                fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            else:
                fig = ax.figure

            # Histogram
            plt.subplot(1, 3, 1)
            sns.histplot(df[var], kde=True, bins=30)
            plt.axvline(mean_val, color='r', linestyle='--', linewidth=1, label='Mean')
            plt.axvline(median_val, color='g', linestyle='-', linewidth=1, label='Median')
            plt.legend()
            plt.title(f'Distribution of {var}')
            plt.xlabel(var)
            plt.ylabel('Frequency')

            # QQ-plot
            plt.subplot(1, 3, 2)
            stats.probplot(df[var], dist='norm', plot=plt)
            plt.title(f'Normality check for {var}')
            plt.xlabel('Theoretical Quantiles')
            plt.ylabel('Ordered Values')
            plt.gca().get_lines()[1].set_color('red')

            # Boxplot
            plt.subplot(1, 3, 3)
            sns.boxplot(x=df[var])
            plt.title(f'Boxplot for {var}')

            # Suptitle and stats text
            plt.suptitle(f'Variable analysis: {var}', fontsize=12)
            plt.figtext(
                0.5, 0.90, stats_text, ha='center', va='top', fontsize=12,
                bbox=dict(facecolor='white', alpha=0.5)
            )

            plt.tight_layout(rect=[0, 0, 1, 0.90])
            plt.show()

    @staticmethod
    def show_piechart(df, var, cmap='Set1'):
        plt.figure()
        ax = plt.gca()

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
        plt.show()

    @staticmethod
    def show_countplot_by_target(df, var, target):
        percent_data = df.groupby(var)[target].value_counts(normalize=True).mul(100).rename('Percentage').reset_index()

        plt.figure(figsize=(10, 6))
        ax = sns.barplot(
            data=percent_data,
            x=var,
            y='Percentage',
            hue=target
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

        plt.title(f'Target by {var}')
        plt.ylabel('Percentage (%)')
        plt.show()

    @staticmethod
    def show_num_corr_heatmap(df):
        corr = df.corr(method='pearson')
        mask = np.triu(np.ones_like(corr, dtype=bool))

        plt.figure(figsize=(8, 5))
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
            cbar_kws={'shrink': 0.75}
        )

        plt.title('Numerical features correlation (Pearson)', fontsize=20, y=1.05)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def show_scatterplot_by_target(df, target, x_var, y_var):
        sns.set_theme(
            style='whitegrid',
            context='notebook',
            rc={
                'axes.facecolor': '#F5F5F5',
                'grid.color': 'gray',
                'axes.edgecolor': '.3'
            }
        )

        plt.figure(figsize=(8, 6))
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
            legend='auto'
        )

        plt.title(f'{x_var} vs {y_var} by {target}')
        plt.tight_layout()
        plt.show()

    @staticmethod
    def show_confusion_matrix(model, X_train_pred, y_train, X_test_pred, y_test):
        print()
        print(f'Confusion Matrix of {model} on train and test sets ')
        print()

        cm_train = confusion_matrix(y_train, X_train_pred)
        cm_test = confusion_matrix(y_test, X_test_pred)
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        sns.heatmap(cm_train, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Predicted 0', 'Predicted 1'],
                    yticklabels=['Actual 0', 'Actual 1'])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix on TrainSet')

        plt.subplot(1, 2, 2)
        sns.heatmap(cm_test, annot=True, fmt='d', cmap='Greens',
                    xticklabels=['Predicted 0', 'Predicted 1'],
                    yticklabels=['Actual 0', 'Actual 1'])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix on TestSet')

        plt.gcf().add_artist(plt.Line2D(
            [0.49, 0.49],
            [0.1, 0.9],
            color='gray',
            linestyle='--',
            linewidth=1,
            transform=plt.gcf().transFigure
        ))

        plt.tight_layout()
        plt.show()

    @staticmethod
    def show_metrics(model, X_train_pred, y_train, X_test_pred, y_test):
        print(f'{model}')
        print(f'roc-auc on Train Set: {roc_auc_score(y_train, X_train_pred)}')
        print(f'roc-auc on Test Set: {roc_auc_score(y_test, X_test_pred)}')
        print()
        print("Classification Report")
        print(classification_report(y_test, X_test_pred))
     
