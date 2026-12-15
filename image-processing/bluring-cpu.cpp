 
#include <opencv2/opencv.hpp>
#include <iostream>

    int main()
    {
        cv::Mat img = cv::imread("C:\\Users\\Administrator\\Desktop\\output2.png");

        cv::Mat out;

        double start = cv::getTickCount();

        cv::blur(img, out, cv::Size(3, 3));

        double end = cv::getTickCount();

        double cpuTime = (end - start) / cv::getTickFrequency() * 1000;

        std::cout << "CPU Blur Time: " << cpuTime << " ms\n";

        cv::imshow("Blur CPU", out);
        cv::waitKey(0);

        bool ok = cv::imwrite("C:/Users/Administrator/Desktop/output1.png", out);

        if (ok)
            std::cout << "Image saved successfully!\n";
        else
            std::cout << "Saving failed!\n";

    }