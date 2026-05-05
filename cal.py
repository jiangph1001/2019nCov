#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
COVID-19 疫情数据预测分析

使用多项式回归模型对疫情数据进行拟合和预测。

@author: greynious
@refactored: AI Assistant
"""

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from matplotlib import pyplot as plt
from dataclasses import dataclass
from typing import Tuple, List, Optional


@dataclass
class Config:
    """配置类，管理所有超参数"""
    BEGIN_DAY: int = 1
    DEFAULT_DAY_NUM: int = 25
    PREDICT_DAY: int = 3
    USE_SUSPECT_FEATURE: bool = False
    TARGET_COLUMN: int = 6
    DATA_FILE: str = "NCPdata.csv"
    DEGREES: List[int] = (5, 6, 7, 8)
    COLORS: List[str] = ("blue", "fuchsia", "orange", "green")
    LABELS: List[str] = ("5", "6", "7", "8")


@dataclass
class ModelResult:
    """模型结果封装类"""
    degree: int
    model: LinearRegression
    poly_transformer: PolynomialFeatures
    predictions: np.ndarray
    days: np.ndarray


def read_data(file_path: str) -> np.ndarray:
    """
    读取疫情数据文件

    Args:
        file_path: CSV 文件路径

    Returns:
        转置后的数据数组，形状为 (7, n_days)
        行顺序: [天数, 武汉感染, 全国感染, 疑似, 死亡, 治愈, 现存感染]
    """
    try:
        data = np.loadtxt(file_path, delimiter=",", comments="#", skiprows=1)
        data = data.T
        return data
    except FileNotFoundError:
        raise FileNotFoundError(f"数据文件 {file_path} 不存在")
    except Exception as e:
        raise RuntimeError(f"读取数据失败: {str(e)}")


def get_feature_by_suspect(
    degree: int,
    day_range: np.ndarray,
    suspect_data: np.ndarray
) -> np.ndarray:
    """
    生成包含疑似人数的组合特征

    Args:
        degree: 多项式次数
        day_range: 天数数组
        suspect_data: 疑似人数数据

    Returns:
        组合特征矩阵
    """
    poly_reg = PolynomialFeatures(degree=degree)
    x_poly = poly_reg.fit_transform(day_range.reshape(-1, 1))

    n_days = day_range.size
    suspect_features = np.zeros((n_days, 3))
    for i in range(3, n_days):
        suspect_features[i] = suspect_data[i - 3:i]

    return np.hstack((x_poly, suspect_features))


def train_polynomial_model(
    x: np.ndarray,
    y: np.ndarray,
    degree: int
) -> Tuple[LinearRegression, PolynomialFeatures]:
    """
    训练多项式回归模型

    Args:
        x: 自变量数据（天数）
        y: 因变量数据
        degree: 多项式次数

    Returns:
        (训练好的模型, 多项式特征转换器)
    """
    poly = PolynomialFeatures(degree=degree)
    x_poly = poly.fit_transform(x.reshape(-1, 1))

    model = LinearRegression()
    model.fit(x_poly, y.reshape(-1, 1))

    return model, poly


def predict_future(
    model: LinearRegression,
    poly: PolynomialFeatures,
    start_day: int,
    num_days: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    预测未来数据

    Args:
        model: 训练好的回归模型
        poly: 多项式特征转换器
        start_day: 起始天数
        num_days: 预测天数

    Returns:
        (预测天数数组, 预测结果数组)
    """
    future_days = np.linspace(start_day, start_day + num_days - 1, num_days)
    future_poly = poly.transform(future_days.reshape(-1, 1))
    predictions = model.predict(future_poly)
    return future_days, predictions.flatten()


def train_and_predict_single(
    x: np.ndarray,
    y: np.ndarray,
    degree: int,
    start_day: int,
    total_days: int
) -> ModelResult:
    """
    训练单个模型并进行预测

    Args:
        x: 历史天数
        y: 历史数据
        degree: 多项式次数
        start_day: 预测起始天数
        total_days: 总共预测的天数（包含历史）

    Returns:
        模型结果对象
    """
    model, poly = train_polynomial_model(x, y, degree)
    days, predictions = predict_future(model, poly, start_day, total_days)
    return ModelResult(
        degree=degree,
        model=model,
        poly_transformer=poly,
        predictions=predictions,
        days=days
    )


def plot_results(
    true_x: np.ndarray,
    true_y: np.ndarray,
    model_results: List[ModelResult],
    title: str = "COVID-19"
) -> None:
    """
    绘制预测结果图

    Args:
        true_x: 真实数据的天数
        true_y: 真实数据
        model_results: 模型结果列表
        title: 图表标题
    """
    plt.figure(figsize=(10, 6))

    for result, color, label in zip(model_results, Config.COLORS, Config.LABELS):
        plt.plot(
            result.days,
            result.predictions,
            color=color,
            linestyle="--",
            marker=",",
            label=label
        )

    plt.scatter(true_x, true_y, c="r", marker="o", label="真实值")
    plt.title(title)
    plt.xlabel("天数")
    plt.ylabel("人数")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def print_predictions(model_results: List[ModelResult], predict_day: int) -> None:
    """
    打印预测结果

    Args:
        model_results: 模型结果列表
        predict_day: 要显示的最后几天的预测数量
    """
    print("\n" + "=" * 50)
    print("预测结果")
    print("=" * 50)

    for result, label in zip(model_results, Config.LABELS):
        print(f"\n{label}次多项式模型:")
        for i in range(predict_day):
            idx = -predict_day + i
            value = np.around(result.predictions[idx], decimals=1)
            print(f"  第{int(result.days[idx])}天: {value}")


def main(config: Optional[Config] = None) -> None:
    """
    主函数

    Args:
        config: 配置对象，使用默认配置如果为 None
    """
    if config is None:
        config = Config()

    np.set_printoptions(suppress=True)

    print("正在读取数据...")
    data = read_data(config.DATA_FILE)

    days = data[0]
    target = data[config.TARGET_COLUMN]
    total_predict_days = int(days[-1]) + config.PREDICT_DAY

    print(f"正在训练 {len(config.DEGREES)} 个多项式回归模型...")
    model_results = []
    for degree in config.DEGREES:
        result = train_and_predict_single(
            x=days,
            y=target,
            degree=degree,
            start_day=config.BEGIN_DAY,
            total_days=total_predict_days
        )
        model_results.append(result)

    print_predictions(model_results, config.PREDICT_DAY)
    plot_results(days, target, model_results)


if __name__ == "__main__":
    main()
