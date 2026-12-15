#include <opencv2/opencv.hpp>
#include <iostream>

int main()
{
    cv::Mat img = cv::imread("C:\\Users\\Administrator\\Desktop\\peppers.tiff");

    if (img.empty())
    {
        std::cout << "Image not found\n";
        return -1;
    }

    cv::imshow("Original", img);

    cv::Mat gray;

    double start = cv::getTickCount();

    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

    double end = cv::getTickCount();

    double cpuTime = (end - start) / cv::getTickFrequency() * 1000;

    std::cout << "CPU GrayScale Time: " << cpuTime << " ms\n";

    cv::imshow("Gray CPU", gray);

    cv::imwrite("gray_cpu.png", gray);

    cv::waitKey(0);

    return 0;
}