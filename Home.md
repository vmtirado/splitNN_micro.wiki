Welcome to the splitNN_micro wiki!
# Split neural networks in ESP32

## Project structure 

````
```
SplitNN_micro 
│   README.md    
└───hello_world_split32
│   │
│   └───esp_split
│       └───.vscode
|    	└───include
|		|	└─── tflite
| 		|
│       └─── lib
│       └───src
|			|	constants.cc
|			|	constants.h
|			|	converted_model_spli1_noquant.tflite
|			|	converted_model_spli2_noquant.tflite
|			|	main.cc
|			|	split1_model.cc
|			|	split1_model.cc


```
````

## Neural network in tensorflow

The first part of this project was to create a fully functional neural network using tensorflow and spliting that neural network in two. 

The files used to do this can be found in the following link

https://drive.google.com/drive/folders/1B47ESCAlVB6-7lAUIam4vl2JMhFOiweZ

The file hello_world_full_NN.ipynb contains the fully trained neural network. After training the neural network and having the weights needed in each layer in order for the model to work the network is exported and saved in that folder. Next the neural network for the split are created manually in the files  hello_world_split1.ipynb and hello_world_split2.ipynb. Split 1 contains the input and the first hidden layer, split2 contains the next two hidden layers and the output. In each of the notebooks the respective layers are created and the weights are uploaded. After testing each split is performing the inference properly they are exported to tensorflow lite. 

The details of how the network was created and how each split was done can be found in the respective notebook

## Uploading the neural network to ESP32

The microcontrollers used for this project were two esp32. During this project we used the framework of PlatfomIO which is specialized in esp32. However the results can be replicated using the arduino IDE by pasting the files found in src folder in an arduino project. 

### Libraries and dependencies 

All the aditional libraries and dependencies needed for this project can be found in the lib folder of the project. In this case we can found the folder for tflite. As long as this folder is in the lib folder there are no problems including the needed libraries in the project.  

### Single ESP32

#### Configuration file

The configuration file for the project is stored in a file called `platfomio.ino`. This file specifies the board that is going to be used as well as the framework. In case of need this will specify other configurations of the project such as serial monitor speed among others. 

The configuration file for this project is the following  

```
[env:esp32dev]
platform = espressif32
board = esp32dev
framework = arduino
; for esp32 devkitv1 uncomment the following lines. for esp32 doit devkitv1 comment them (windows)
; for linux leave them commented as well
monitor_rts = 0
monitor_dtr = 0

```

If the code is going to be run in linux the last two lines must be commented. 

For windows when using the espdevkitv1 board the last two lines must be uncommented. 

#### Code explanation

``` c++
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"
#include "constants.h"
#include "split1_model.h"
#include "split2_model.h"
#include "output_handler.h"
#include "split_handler.h"
#include <Arduino.h>
```

In the first five lines we include the tensorflowlite files needed for the project to work in lines 7 and 8 we import the tensorflowlite files containing the information of each split. In lite 9 the function used to print the output  in console and in line 10 we import a function designed to take the output of the first split and pass it as an input of the second split. 

Next we create the namespace for the variables used throughout the code 

```c++ showLineNumbers
namespace {
tflite::ErrorReporter* error_reporter = nullptr;
// For the first split
const tflite::Model* model_split1 = nullptr;
tflite::MicroInterpreter* interpreter_1 = nullptr;
TfLiteTensor* input_1 = nullptr;
TfLiteTensor* output_1 = nullptr;
//For the second split 
const tflite::Model* model_split2 = nullptr;
tflite::MicroInterpreter* interpreter_2 = nullptr;
TfLiteTensor* input_2 = nullptr;
TfLiteTensor* output_2 = nullptr;

int inference_count = 0;

// Create an area of memory to use for input, output, and intermediate arrays.
// Minimum arena size, at the time of writing. After allocating tensors
// you can retrieve this value by invoking interpreter.arena_used_bytes().
const int kModelArenaSize = 2468;
// Extra headroom for model + alignment + future interpreter changes.
const int kExtraArenaSize = 560 + 16 + 100;
const int kTensorArenaSize = kModelArenaSize + kExtraArenaSize;
uint8_t tensor_arena_1[kTensorArenaSize];
uint8_t tensor_arena_2[kTensorArenaSize];
}  // namespace
```

In line 2 we we define a `MicroErrorReporter` instance. The `MicroErrorReporter` class is defined in [*micro_error_reporter.h*](https://oreil.ly/AkZrm). It provides a mechanism for logging debug information during inference. We’ll be calling it to print debug information, and the TensorFlow Lite for Microcontrollers interpreter will use it to print any errors it encounters.

 In line 3 we define a `Model` instance.  This variable represents the model of the first split of the network.  We initialize it in nullptr and later on we will assign the model created in the jupyter notebook to this variable. 

In line 4 we create a `MicroInterpreter` instance for the first split of the network named `interpreter_1`.  This class  will execute our model on the data we provide.

Finally in lines 5 and 6 we create 2 tensors in which we will store the input and output values of the first split of the neural network. Lines 7 to 10 we do exactly the same for the second split of the neural network . 

In line 11 we create an int two store the number of inferences the program has made so far, later on we will use this variable to move through the inputs of the sine function. Lines 12 to 14 we define an arena of memory used for all the arrays needed throughout the program, and some extra space in case of need. In the last two lines we create 2 arenas (one for each split) and assign to them the memory space we previously calculated. 

Next we define the setup function of the program containing four main parts, the first one creates the error reporter, the second one maps the models obtained from the jupyter notebooks to the model objects created previously the third one creates the interpreters for each models and the last one assigns the pointers of the interpreter input and output function its respective variables. 

```c++
void setup() {
  Serial.begin(9600);
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

//-----------------------------------------Maping the models---------------------
  // Map the model of the first split
  model_split1 = tflite::GetModel(split1_model);
  if (model_split1->version() != TFLITE_SCHEMA_VERSION) {
    TF_LITE_REPORT_ERROR(error_reporter,
                         "Model provided is schema version %d not equal "
                         "to supported version %d.",
                         model_split1->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  // Map the model of the second split
  model_split2= tflite::GetModel(split2_model);
  if (model_split2->version() != TFLITE_SCHEMA_VERSION) {
    TF_LITE_REPORT_ERROR(error_reporter,
                         "Model provided is schema version %d not equal "
                         "to supported version %d.",
                         model_split2->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

//------------------------------Creating interpreters for the first split ------------

  static tflite::AllOpsResolver resolver_1;

  // Build an interpreter to run the model_split1 with.
  static tflite::MicroInterpreter static_interpreter_1(
      model_split1, resolver_1, tensor_arena_1, kTensorArenaSize, error_reporter);
  interpreter_1 = &static_interpreter_1;

  // Allocate memory from the tensor_arena for the model's tensors.
  TfLiteStatus allocate_status_1 = interpreter_1->AllocateTensors();
  if (allocate_status_1 != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "AllocateTensors() failed");
    return;
  }
//-----------------Creating interpreters for the second split ------------------------

  static tflite::AllOpsResolver resolver_2;

  // Build an interpreter to run the model_split12with.
  static tflite::MicroInterpreter static_interpreter_2(
      model_split2, resolver_2, tensor_arena_2, kTensorArenaSize, error_reporter);
  interpreter_2 = &static_interpreter_2;

  // Allocate memory from the tensor_arena for the model's tensors.
  TfLiteStatus allocate_status_2 = interpreter_2->AllocateTensors();
  if (allocate_status_2 != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "AllocateTensors() failed");
    return;
  }

  // Obtain pointers to the model's input and output tensors.
  input_1 = interpreter_1->input(0);
  output_1 = interpreter_1->output(0);

  input_2 = interpreter_2->input(0);
  output_2 = interpreter_2->output(0);
  // Keep track of how many inferences we have performed.
  inference_count = 0;
}
```

In lines 3 and 4 of the code we create an error reporter an initialize the variable error_reporter previously created to it. 

In the next part of the code we map the first split model to the instance created preoviously.  This takes our model data array (defined in the file [*"split1_model.h"*](https://oreil.ly/m68Wj)) and pass it into a method named `GetModel()`. This method returns a `Model` pointer, which is assigned to a variable named `model_split1`. The variable represents the model for the first split. Next we check that the models versions match, if they do not we log an error in the `error_reporter`. The same is done for the second split of the network. 

In the second part of the code we create the interpreters for the models. We create an instance of `AllOpsResolver`. This class, defined in [*all_ops_resolver.h*](https://oreil.ly/O0qgy), is what allows the TensorFlow Lite for Microcontrollers interpreter to access *operations*. The `AllOpsResolver` class knows all of the operations that are available to TensorFlow Lite for Microcontrollers and is able to provide them to the interpreter.

To create an interpreter we pass in most of the objects we’ve created so far to its constructor, and assign the pointer returned by the method to the variables `interpreter_1` and `interpreter_2`  respectably. Once the interpreters are created we call the function `AllocateTensors()` if an error occurs it is reported. 

Finally we obtain the pointers for the input and the outputs of the model's inputs and outputs tensors of the first and second split. 

Last but certainly not least we define the loop function that the program will run 

```c++
void loop() {
  float position = static_cast<float>(inference_count) /
                   static_cast<float>(kInferencesPerCycle);
  float x_val = position * kXrange;

  // Place our calculated x value in the model's input tensor
  input_1->data.f[0] = x_val;
   
  // Run inference, and report any error
  TfLiteStatus invoke_status_1 = interpreter_1->Invoke();
  if (invoke_status_1 != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "Invoke failed on x_val: %f\n",
                         static_cast<double>(x_val));
    return;
  }

 
 float output1_length = output_1->bytes / sizeof(float);
  pointer_updater(error_reporter,  output_1->data.f, input_2->data.f, output1_length);
   
  // Run inference, and report any error
  TfLiteStatus invoke_status_2 = interpreter_2->Invoke();
  if (invoke_status_2 != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "Invoke failed on x_val: %f\n",
                         static_cast<double>(x_val));
    return;
  }

 float y_val = output_2->data.f[0];  
  // Increment the inference_counter, and reset it if we have reached
  // the total number per cycle
  inference_count += 1;
  if (inference_count >= kInferencesPerCycle) inference_count = 0;
}
```

In lines 2 and 3 we calculate the input of the first split of the neural network.  In line 4 we place the calculated value on the input tensor of the first split model `input_1` . 

 In line 5 we invoke the interpreter of the first model. This will take the value of the input tensor `input_1` and run it through the model using the `invoke()` method. The result will be stored in `output_1` In this case the model associated with the `interpreter_1` is model_split1, which is why when calling the method `invoke()`  the inference is runed for model_split1. In lines 6-8 we call the error_reporter in case an error occurred while ruining the inference. 

In line 10 we call the method `pointer_updater` defined in [*split_handler.h*]() . This method takes the values stored in `output_1` and places them in  the tensor `input_2`. The code is the following.

```c++
#include "split_handler.h"
#include <Arduino.h>
bool pointer_updater(tflite::ErrorReporter* error_reporter,
                              float* input,float* output, int input_length){

    for (int i = 0; i < input_length; ++i) {
        output[i]=input[i];
        //Serial.print("Hello");
  }
  return true;
}
```



Next  in line 11 we use the invoke the interpreter of the second model. As a result the output of the second split will be stored in `output_2`. In lines 12-14 we call the error_reporter in case an error occurred while ruining the inference. 

Finally in line 13 we store the value of  `output_2`  to a variable stored `y_val`. This variable contains the y value associated with the sine of the x_value given as input of the first split of the neural network. 

In the last 2 lines we increment the value of the x_value for the next inference. 



### Two ESP32 connected through serial ports

In this project we will implement the same split network for the sine function as before. However we will use 2 esp32 that communicate through serial port with each other. Just as before the first split has the input layer and the first hidden layer and the second split has 2 hidden layers and the output layer. Two differentiate the esp32 and their role we will call the esp32 containing the first split sender and the esp32 containing the second split receiver. 

For this project each esp32 will have a separate platformio project running the configuration file is the same as the one mentioned previously 

#### Code explanation : First esp32 (sender)

As in the previous project the first thing we do is to include the necesary libraries 

```c++
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "constants.h"
#include "split1_model.h"
#include "output_handler.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"
#include <Arduino.h>
```

Most of the libraries are the same as before, however for this esp only the first model `split1_model.h` is included. Also for this implementation the `pointer_updater`method  isn't required, thus its library is not included. 

Next we create the variables needed for the programs and define the pins we are going to use for serial comunication 

```c++
#define RXp2 16
#define TXp2 17

int flag =0 
```

In this case the Rx pin is number 16 and the Tx pin is number 17. 

The variable flag is used to determined the state of the program, this will be explained in the loop function.  

Next we define a namespace as in the previous project. 

```c++
namespace {
tflite::ErrorReporter* error_reporter = nullptr;
// For the first split
const tflite::Model* model_split1 = nullptr;
tflite::MicroInterpreter* interpreter_1 = nullptr;
TfLiteTensor* input_1 = nullptr;
TfLiteTensor* output_1 = nullptr;

int inference_count = 0;

const int kModelArenaSize = 2468;
// Extra headroom for model + alignment + future interpreter changes.
const int kExtraArenaSize = 560 + 16 + 100;
const int kTensorArenaSize = kModelArenaSize + kExtraArenaSize;
uint8_t tensor_arena_1[kTensorArenaSize];
}
```

In this esp32 we create the same objects created before, however we create the variables for split1 of the neural network only. 

Here comes a slightly diferent part. 

```c++
union float_split
{
    uint8_t     fBytes[sizeof( float )];
    float       fValue;
};
float_split flt;
```

We create a union in order to manage the float numbers that are going to be send through serial from the sender to the receiver this union allows the array of bytes to be stored in the same memory alocation as the float in it. This way we can deconstruct floats into an array of bytes that is going to be sent through serial. 

Next we define the setup method, 

```c++
void setup() {
  Serial.begin(9600);
  Serial2.begin(115200, SERIAL_8N1, RXp2, TXp2);
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  model_split1 = tflite::GetModel(split1_model);
  if (model_split1->version() != TFLITE_SCHEMA_VERSION) {
    TF_LITE_REPORT_ERROR(error_reporter,
                         "Model provided is schema version %d not equal "
                         "to supported version %d.",
                         model_split1->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  static tflite::AllOpsResolver resolver_1;

  // Build an interpreter to run the model_split1 with.
  static tflite::MicroInterpreter static_interpreter_1(
      model_split1, resolver_1, tensor_arena_1, kTensorArenaSize, error_reporter);
  interpreter_1 = &static_interpreter_1;

  // Allocate memory from the tensor_arena for the model's tensors.
  TfLiteStatus allocate_status_1 = interpreter_1->AllocateTensors();
  if (allocate_status_1 != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "AllocateTensors() failed");
    return;
  }

  // Obtain pointers to the model's input and output tensors.
  input_1 = interpreter_1->input(0);
  output_1 = interpreter_1->output(0);


  // Keep track of how many inferences we have performed.
  inference_count = 0;
}
```



In the first line we define the first serial to run in 9600, this serial is going to be used to print information from the program. In the second line we define Serial2 which is going to be used for communication.  The rest of the method is the same as before with one difference. Everything is defined for a single split. 

Next is the loop method. 

```c++
void loop() {

if (flag==0){
    if(Serial2.available()){
    char data=Serial2.read();
    if(data=='*'){
      Serial.println("receiver solicito envio");
      flag=1;
    }
  }
}
if (flag==1){
  float position = static_cast<float>(inference_count) /
                   static_cast<float>(kInferencesPerCycle);
  float x_val = position * kXrange;

  // Place our calculated x value in the model's input tensor
  input_1->data.f[0] = x_val;
   
  // Run inference, and report any error
  TfLiteStatus invoke_status_1 = interpreter_1->Invoke();
  if (invoke_status_1 != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "Invoke failed on x_val: %f\n",
                         static_cast<double>(x_val));
    return;
  }
 
 float output1_length = output_1->bytes / sizeof(float);
  for (int i = 0; i <= output1_length; ++i) {
        float n = output_1->data.f[i];
        flt.fValue=n;
        Serial2.write( flt.fBytes, sizeof( float ) );
        Serial.println(flt.fValue,4);
        delay(30);
  }
  Serial2.write('<'); 
   
  inference_count += 1;
  if (inference_count >= kInferencesPerCycle) inference_count = 0;
  flag=0;

}

  

}
```

This loop function has 2 parts. The first one when `flag=0` the other when `flag=1`. 

When  `flag=0`  the esp is waiting for the receiver to send a special caracter meaning he is ready to receive the data. Once the character is read the variable is changed to 1. 

When  `flag=1` the esp32 uses the invoke method just as before, the only difference is that it takes the output value which is an array and sends each value through serial.  This can be seen below 

```c++
 float output1_length = output_1->bytes / sizeof(float);
  for (int i = 0; i <= output1_length; ++i) {
        float n = output_1->data.f[i];
        flt.fValue=n;
        Serial2.write( flt.fBytes, sizeof( float ) );
        Serial.println(flt.fValue,4);
        delay(30);
  }
  Serial2.write('<'); 
   
  inference_count += 1;
  if (inference_count >= kInferencesPerCycle) inference_count = 0;
  flag=0;

}
```

Once all the values of the output are send the sender sends an special character ` < ` to tell the receiver he is done sending. We update the inference count for the x_value just as before and go once again to waiting state `flag=0` 



#### Code explanation : Second esp32 (receiver)

As in the previous project the first thing we do is to include the necesary libraries 

```c++
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "constants.h"
#include "model.h"
#include "output_handler.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"
#include <Arduino.h>
```

Most of the libraries are the same as before, however for this esp only the first model `split1_model.h` is included. Also for this implementation the `pointer_updater`method  isn't required, thus its library is not included. 

Next we create the variables needed for the programs and define the pins we are going to use for serial comunication 

```c++
#define RXp2 16
#define TXp2 17

 float serial_data;
 unsigned char serial_buffer[4];
 float input2[16];
 int flag=0;
 int pos=0; 
```

In this case the Rx pin is number 16 and the Tx pin is number 17. 

We create a serial_data and serial_buffer to construct the bytes received through serial form the sender. And an array of 16 floats which is the input of the second split. We created auxiliary values just as for the first esp32 

Next we define a namespace as in the previous project. 

```c++
namespace {
tflite::ErrorReporter* error_reporter = nullptr;
// For the first split
const tflite::Model* model_split1 = nullptr;
tflite::MicroInterpreter* interpreter_1 = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

int inference_count = 0;

const int kModelArenaSize = 2468;
// Extra headroom for model + alignment + future interpreter changes.
const int kExtraArenaSize = 560 + 16 + 100;
const int kTensorArenaSize = kModelArenaSize + kExtraArenaSize;
uint8_t tensor_arena_1[kTensorArenaSize];
}
```

In this esp32 we create the same objects created before, however we create the variables for split2 of the neural network only. 





```c++
void setup() {
  Serial.begin(9600);
  Serial2.begin(115200, SERIAL_8N1, RXp2, TXp2);

  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  model = tflite::GetModel(split2_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    TF_LITE_REPORT_ERROR(error_reporter,
                         "Model provided is schema version %d not equal "
                         "to supported version %d.",
                         model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }
  static tflite::AllOpsResolver resolver;

  // Build an interpreter to run the model with.
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  // Allocate memory from the tensor_arena for the model's tensors.
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "AllocateTensors() failed");
    return;
  }

  // Obtain pointers to the model's input and output tensors.
  input = interpreter->input(0);
  output = interpreter->output(0);

  // Keep track of how many inferences we have performed.
  inference_count = 0;
}
```

In the first line we define the first serial to run in 9600, this serial is going to be used to print information from the program. In the second line we define Serial2 which is going to be used for communication.  The rest of the method is the same as before with one difference. Everything is defined for a single split. 



Next comes the loop method. For the receiver the variable `flag` can take values from 0 to 3. 

```c++
// The name of this function is important for Arduino compatibility.
void loop() {
  if (flag==0){
    Serial2.write('*');
    Serial.println("Solicite datos");
    flag=1;
  }
 
```

When `flag=0` we send the character `*` through serial for the sender to know we are ready to receive.`flag=1` is reserved for the method in charge to receive the data `serialEvent2`. Once we are ready to receive we change to `flag=1` 

```c++
void serialEvent2(){
  if(Serial2.available()){
    if(flag==1){
      if (Serial2.readBytesUntil('<',serial_buffer, sizeof(float)) >0 ){
        memcpy(&serial_data, serial_buffer, sizeof(float));
        input2[pos]=serial_data;
        Serial.println(serial_data,4);
        pos++;
        
      }else{
        Serial.println("done");
        flag=2;
      }
    }
  }
}
```

When `flag=1`  the `serialEvent2` checks the data stored in the serial buffer and starts reading each array of bytes until it find the value `<` the special character used by sender to show he is done sending. In this method we assign the data stored in `serial_buffer` to the float `serial_data` later that float is saved in the next position of `input2` the input vector of the split2. Once the reading is done the value of flag is `flag=2 `

Here comes the next part of the loop method. 

```c++
 if(flag==2){
    for(int i=0; i<=16;i++){
      input->data.f[i]= input2[i];
    }

    float input_length= input->bytes / sizeof(float);

    // Run inference, and report any error
    TfLiteStatus invoke_status = interpreter->Invoke();
    if (invoke_status != kTfLiteOk) {
      TF_LITE_REPORT_ERROR(error_reporter, "Invoke failed on x_val: %f\n",
                          static_cast<double>(1));
      return;
    }

    // Read the predicted y value from the model's output tensor
    float y_val = output->data.f[0];

    Serial.printf("salida: %f\n", y_val);
    flag=3;
 }
```

First we assign each float in the vector `input2`to the input vector of the network `input->data.f[i]` after this we run the rest of the inference just as before and assign the output of the network to `y_val` 
















