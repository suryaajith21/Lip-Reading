import tensorflow as tf
from tensorflow.keras.layers import (
    Conv3D, ZeroPadding3D, MaxPooling3D, Dense, Activation, 
    Bidirectional, LSTM, TimeDistributed, Flatten, Input, Dropout
)
from tensorflow.keras.models import Model

def build_model(input_shape=(75, 46, 140, 1), vocab_size=41):
    input_data = Input(shape=input_shape, name='input')

    x = ZeroPadding3D(padding=(1, 2, 2))(input_data)
    x = Conv3D(32, (3, 5, 5), strides=(1, 2, 2), padding='same', activation='relu')(x)
    x = MaxPooling3D(pool_size=(1, 2, 2), strides=(1, 2, 2))(x)

    x = ZeroPadding3D(padding=(1, 2, 2))(x)
    x = Conv3D(64, (3, 5, 5), strides=(1, 1, 1), padding='same', activation='relu')(x)
    x = MaxPooling3D(pool_size=(1, 2, 2), strides=(1, 2, 2))(x)

    x = ZeroPadding3D(padding=(1, 2, 2))(x)
    x = Conv3D(96, (3, 3, 3), strides=(1, 1, 1), padding='same', activation='relu')(x)
    x = MaxPooling3D(pool_size=(1, 2, 2), strides=(1, 2, 2))(x)

    x = TimeDistributed(Flatten())(x)

    x = Bidirectional(LSTM(128, return_sequences=True, kernel_initializer='Orthogonal'))(x)
    x = Bidirectional(LSTM(128, return_sequences=True, kernel_initializer='Orthogonal'))(x)

    x = Dense(vocab_size, kernel_initializer='he_normal', activation='softmax')(x)

    model = Model(inputs=input_data, outputs=x, name='lipnet')
    return model